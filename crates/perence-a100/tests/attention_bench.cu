#include "../kernels/attention.cuh"
#include <algorithm>
#include <cassert>
#include <cstdio>
#include <cmath>
#include <numeric>
#include <vector>

static void ck(cudaError_t rc) {
    if (rc!=cudaSuccess) {
        fprintf(stderr,"%s\n",cudaGetErrorString(rc));
        std::abort();
    }
}

template<typename T>
T *allocate(size_t n) {
    T *p=nullptr;
    ck(cudaMalloc(&p,n*sizeof(T)));
    return p;
}

template<class T> std::vector<T> host(const T *src,size_t n) {
    std::vector<T> out(n);
    ck(cudaMemcpy(out.data(),src,n*sizeof(T),cudaMemcpyDeviceToHost));
    return out;
}

__host__ __device__ float sample(unsigned p,unsigned seed) {
    unsigned v=seed+p*0x9e3779b1u;
    v^=v>>17;
    v*=0x85ebca6bu;
    v^=v>>13;
    return float(int(v&65535u)-32768)/16384.f;
}

template<class T>
__global__ void fill(T *p,size_t n,unsigned seed){
    for (size_t j=blockIdx.x*blockDim.x+threadIdx.x;j<n;j+=blockDim.x*gridDim.x)
        p[j]=T(sample(j,seed));
}

__global__ void fill_keys(BF *keys,int n) {
    for(int j=blockIdx.x*256+threadIdx.x;j<n;j+=gridDim.x*256)
        keys[key_column(j)]=BF(sample(j,518));
}

__global__ void pack_queries(float *ix) {
    float *q=ix+blockIdx.x*640;
    int c=threadIdx.x;
    sparse80::pack_query(q,c,q[c]);
}

template<class F>
float bench(cudaStream_t stream,F f,int loops) {
    cudaGraph_t graph;
    cudaGraphExec_t exec;
    cudaEvent_t begin,end;
    ck(cudaStreamBeginCapture(stream,cudaStreamCaptureModeThreadLocal));
    f();
    ck(cudaStreamEndCapture(stream,&graph));
    ck(cudaGraphInstantiate(&exec,graph,0));
    ck(cudaEventCreate(&begin));
    ck(cudaEventCreate(&end));
    ck(cudaGraphLaunch(exec,stream));
    ck(cudaGraphLaunch(exec,stream));
    ck(cudaEventRecord(begin,stream));
    for(int j=0;j<loops;j++) ck(cudaGraphLaunch(exec,stream));
    ck(cudaEventRecord(end,stream));
    ck(cudaEventSynchronize(end));
    float ms;
    ck(cudaEventElapsedTime(&ms,begin,end));
    ck(cudaGraphExecDestroy(exec));
    ck(cudaGraphDestroy(graph));
    ck(cudaEventDestroy(begin));
    ck(cudaEventDestroy(end));
    return ms*1000.f/loops;
}

void trial(int batch,int len,int context) {
    assert(batch>0 && len>0 && len<=context && context*batch<=1048576);
    int m=batch*len,capacity=((context+255)/256)*batch*256;
    int stride=512;
    while(stride<context/4) stride*=2;
    int loops=std::max(2,std::min(100,8192/m));
    if (stride>32768) loops=std::min(loops,10);
    std::vector<Row> rows(m);
    std::vector<int> pages(batch*4096,-1);
    for(int b=0;b<batch;b++) {
        int count=(context+255)/256;
        for(int p=0;p<count;p++) pages[b*4096+p]=(b%2?b*count+p:b*count+count-p-1);
        for(int j=0;j<len;j++) {
            auto &r=rows[b*len+j];
            r.slot=b;
            r.pos=r.rope=context-len+j;
        }
    }
    auto *map=allocate<int>(pages.size());
    auto *device_rows=allocate<Row>(m);
    ck(cudaMemcpy(map,pages.data(),pages.size()*sizeof(int),cudaMemcpyHostToDevice));
    ck(cudaMemcpy(device_rows,rows.data(),m*sizeof(Row),cudaMemcpyHostToDevice));
    auto *ix=allocate<float>(m*640);
    auto *qkv=allocate<float>(m*9216);
    auto *query=allocate<float>(m*4096);
    auto *out=allocate<float>(m*4096);
    auto *cache=allocate<BF>(size_t(capacity)*1024);
    auto *keys=allocate<BF>(capacity*32);
    auto *scores=allocate<float>(std::max(size_t(stride)*m+selection_words(m,stride),size_t(2<<20)));
    auto *top=allocate<int>(m*512);
    fill<<<1024,256>>>(ix,m*640,119);
    if(stride>512) pack_queries<<<m,512>>>(ix);
    fill<<<1024,256>>>(qkv,m*9216,193);
    fill<<<1024,256>>>(query,m*4096,11);
    fill<<<1024,256>>>(cache,size_t(capacity)*1024,2937);
    fill_keys<<<1024,256>>>(keys,capacity*32);
    ck(cudaDeviceSynchronize());
    cudaStream_t st;
    ck(cudaStreamCreateWithFlags(&st,cudaStreamNonBlocking));
    bool counted=false;
    auto score=[&] {
        counted=launch_scores(st,device_rows,map,keys,ix,m,len,stride,scores,true);
    };
    auto select=[&] {
        launch_select(st,device_rows,scores,m,stride,top,counted);
    };
    auto attn=[&] {
        launch_attention(st,device_rows,map,qkv,query,cache,top,out,m,len,stride,scores);
    };
    float score_us=0,select_us=0;
    if(stride>512) {
        score_us=bench(st,score,loops);
        select_us=bench(st,select,loops);
    }
    auto selected=host(top,size_t(m)*512);
    auto physical_at=[&](int slot,int token){return pages[slot*4096+token/256]*256+token%256;};
    double score_error=0;
    if(stride>512){
        int i=m-1;
        int groups=(rows[i].pos+1)/4;
        auto scores_cpu=host(scores+size_t(i)*stride,groups);
        for(int j=0;j<groups;j+=std::max(1,groups/4096)){
            int p=physical_at(rows[i].slot,j*4)/4;
            double target=0.;
            for (int h=0;h<4;h++){
                double s=0.;
                for (int c=0;c<128;c++)
                    s+=double(sample(i*640+h*128+c,119))*float(BF(sample(p*128+c,518)));
                target+=std::max(0.,s);
            }
            score_error=std::max(score_error,std::abs(target-scores_cpu[j]));
        }
        std::vector<int> order(groups);
        std::iota(order.begin(),order.end(),0);
        std::stable_sort(order.begin(),order.end(),[&](int a,int b){return scores_cpu[a]>scores_cpu[b];});
        order.resize(512);
        std::sort(order.begin(),order.end());
        auto got=selected;
        auto start=got.begin()+i*512;
        std::sort(start,start+512);
        assert(std::equal(order.begin(),order.end(),start));
    }
    float attn_us=bench(st,attn,loops);
    auto result=host(out,size_t(m)*4096);
    double peak=0.,norm=0.,sq=0.;
    for(int i:{0,m/2,m-1}) {
        int count=rows[i].pos+1,groups=count/4,n=std::min(groups,512)*4+count%4;
        for(int h:{0,7,8,15}) {
            std::vector<double> ref(256);
            double den=0;
            for(int j=0;j<n;j++) {
                int logical=groups<=512?j:(j<2048?selected[i*512+j/4]*4+j%4:groups*4+j-2048);
                assert(logical>=0 && logical<count);
                int p=physical_at(rows[i].slot,logical)*1024+h/8*256;
                double dot=0.;
                for(int c=0;c<256;c++)
                    dot+=double(sample(i*4096+h*256+c,11))*float(BF(sample(p+c,2937)));
                double w=exp(dot*.0625);
                den+=w;
                for(int c=0;c<256;c++) ref[c]+=w*float(BF(sample(p+512+c,2937)));
            }
            for (int c=0;c<256;c++) {
                double gate=1./(1.+exp(-double(sample(i*9216+h*512+256+c,193))));
                double expected=gate*ref[c]/den;
                double value=result[i*4096+h*256+c];
                double diff=value-expected;
                peak=std::max(peak,std::abs(diff));
                norm+=expected*expected;
                sq+=diff*diff;
            }
        }
    }
    double relative=sqrt(sq/norm);
    printf("{\"batch\":%d,\"len\":%d,\"ctx\":%d,\"score_us\":%.3f,\"select_us\":%.3f,\"attn_us\":%.3f,\"score_max\":%.7g,\"rel_l2\":%.7g,\"peak\":%.7g}\n",batch,len,context,score_us,select_us,attn_us,score_error,relative,peak);
    assert(std::isfinite(relative) && relative<2.e-5 && peak<1.e-5 && score_error<1.e-4);
    if(m==1 && context>=2048) assert(attn_us<100.f);
    if(len>=128 && stride>=8192) assert(score_us<float(m)*stride*0.0002f);
    if(m>=128 && context>=4096) assert(attn_us<6.f*m);
    if(stride>=65536 && m<=128) assert(select_us<1000.f);
    if(len>=128 && stride>=131072) assert(score_us<float(m)*stride*3.5e-5f);
    if(m>=16 && m<=64 && context>=4096) assert(attn_us<250.f);
    ck(cudaStreamDestroy(st));
    ck(cudaFree(map));ck(cudaFree(device_rows));ck(cudaFree(ix));ck(cudaFree(qkv));ck(cudaFree(query));
    ck(cudaFree(out));ck(cudaFree(cache));ck(cudaFree(keys));ck(cudaFree(scores));ck(cudaFree(top));
}

int main(int argc,char **argv) {
    setbuf(stdout,nullptr);
    for(int i=1;i<argc;i++) {
        int b=0,l=0,c=0;
        assert(sscanf(argv[i],"%dx%dx%d",&b,&l,&c)==3);
        trial(b,l,c);
    }
}
