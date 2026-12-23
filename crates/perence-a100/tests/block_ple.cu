#include "../kernels/block.cuh"
#include <algorithm>
#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <vector>

static void checked(cudaError_t code,int line) {
    if(code!=cudaSuccess) {
        fprintf(stderr,"line %d %s\n",line,cudaGetErrorString(code));
        std::exit(2);
    }
}

#define OK(call) checked((call),__LINE__)

template<class T>
struct Array {
    T *p;
    explicit Array(size_t n) {OK(cudaMalloc(&p,sizeof(T)*n));}
    ~Array() {OK(cudaFree(p));}
};

constexpr int k=8192;

template<class T>
__global__ void init(T *out,int n,unsigned seed) {
    int i=blockIdx.x*256+threadIdx.x;
    if(i>=n) return;
    unsigned v=seed+i;
    v=(v^(v>>16))*0x7feb352du;
    v=(v^(v>>15))*0x846ca68bu;
    v^=v>>16;
    out[i]=T(float(int(v%65537)-32768)/5129.f);
}

__global__ void mismatch(const float *x,const float *y,int n,int *error) {
    int i=blockIdx.x*256+threadIdx.x;
    if(i<n && (!isfinite(x[i]) || __float_as_uint(x[i])!=__float_as_uint(y[i]))) atomicMin(error,i);
}

static void equal(const char *name,const float *x,const float *y,int n,int *err) {
    OK(cudaMemset(err,0x7f,sizeof(int)));
    mismatch<<<(n+255)/256,256>>>(x,y,n,err);
    int index;
    OK(cudaMemcpy(&index,err,sizeof(int),cudaMemcpyDeviceToHost));
    if(index<n) {
        fprintf(stderr,"different %s at row %d channel %d\n",name,index/k,index%k);
        std::exit(3);
    }
}

template<class Run>
float elapsed(Run fn,int n) {
    cudaEvent_t begin,end;
    OK(cudaEventCreate(&begin));
    OK(cudaEventCreate(&end));
    fn();
    float times[5];
    for(float &t:times) {
        OK(cudaEventRecord(begin));
        for(int i=0;i<n;i++) fn();
        OK(cudaEventRecord(end));
        OK(cudaEventSynchronize(end));
        OK(cudaEventElapsedTime(&t,begin,end));
    }
    OK(cudaEventDestroy(begin));
    OK(cudaEventDestroy(end));
    std::sort(times,times+5);
    return times[2]*1000.f/n;
}

static void trial(const std::vector<int> &lengths,bool trace=false,bool packed=false) {
    std::vector<int2> offsets;
    std::vector<Row> meta;
    int width=0,batch=int(lengths.size());
    for(int i=0;i<batch;i++) {
        width=std::max(width,lengths[i]);
        offsets.push_back({int(meta.size()),lengths[i]});
        for(int j=0;j<lengths[i];j++) {
            Row row{};
            row.slot=batch-i;
            row.pos=217+j;
            meta.push_back(row);
        }
    }
    int m=int(meta.size()),n=(m+1)*k,h=(batch+2)*9*k;
    Array<int2> spans(batch);
    Array<Row> rows(m);
    Array<int> err(1);
    Array<float> x(n),g(n),a(n),b(n),old(h),state(h),ra(trace?n:1),rb(trace?n:1);
    Array<BF> w(4*k);
    OK(cudaMemcpy(rows.p,meta.data(),m*sizeof(Row),cudaMemcpyHostToDevice));
    OK(cudaMemcpy(spans.p,offsets.data(),batch*sizeof(int2),cudaMemcpyHostToDevice));
    init<<<n/256,256>>>(x.p,n,107);
    init<<<n/256,256>>>(g.p,n,229);
    init<<<n/256,256>>>(a.p,n,371);
    init<<<h/256,256>>>(old.p,h,435);
    init<<<4*k/256,256>>>(w.p,4*k,589);
    if(trace) {
        OK(cudaMemset(ra.p,0,n*sizeof(float)));
        OK(cudaMemset(rb.p,0,n*sizeof(float)));
    }
    auto reset=[&] {
        init<<<n/256,256>>>(b.p,n,371);
        init<<<h/256,256>>>(state.p,h,435);
    };
    auto base=[&] {
        if(packed) ple_conv<true><<<dim3(32,batch),256>>>(rows.p,0,x.p,g.p,w.p,old.p,a.p,nullptr,spans.p);
        else ple_conv<<<dim3(32,batch),256>>>(rows.p,width,x.p,g.p,w.p,old.p,a.p,trace?ra.p:nullptr);
    };
    auto run=[&] {
        launch_ple(nullptr,rows.p,batch,packed?m:width,x.p,g.p,w.p,state.p,b.p,trace?rb.p:nullptr,packed?spans.p:nullptr,width);
    };
    if(packed) {
        cudaStream_t stream;
        cudaGraph_t graph;
        OK(cudaStreamCreate(&stream));
        OK(cudaStreamBeginCapture(stream,cudaStreamCaptureModeThreadLocal));
        launch_ple(stream,rows.p,batch,m,x.p,g.p,w.p,state.p,b.p,nullptr,spans.p,width);
        OK(cudaStreamEndCapture(stream,&graph));
        size_t count=1;
        cudaGraphNode_t node;
        OK(cudaGraphGetNodes(graph,&node,&count));
        assert(count==1);
        cudaKernelNodeParams params;
        OK(cudaGraphKernelNodeGetParams(node,&params));
        const auto grid=params.gridDim;
        assert(grid.y*grid.z<=3u*(batch+m/12));
        if(width<9) assert(grid.y==unsigned(batch) && grid.z==1);
        OK(cudaGraphDestroy(graph));
        OK(cudaStreamDestroy(stream));
    }
    auto compare=[&] {
        equal("input",a.p,b.p,n,err.p);
        equal("history",old.p,state.p,h,err.p);
        if(trace) equal("trace",ra.p,rb.p,n,err.p);
    };
    reset();
    base();
    run();
    compare();
    if(!packed && !trace && batch==1 && m>1) {
        reset();
        int i=0;
        for(int size:{1,2,7,8,9,10,16,31,33,257,1024,m}) {
            int len=std::min(size,m-i);
            if(!len) break;
            launch_ple(nullptr,rows.p+i,1,len,x.p+i*k,g.p+i*k,w.p,state.p,b.p+i*k);
            i+=len;
        }
        compare();
    }
    int it=std::clamp(2048/m,2,32);
    float us=elapsed(base,it),fast=elapsed(run,it);
    printf("{\"rows\":%d,\"batch\":%d,\"width\":%d,\"trace\":%d,\"packed\":%d,\"before_us\":%.3f,\"after_us\":%.3f}\n",
           m,batch,width,int(trace),int(packed),us,fast);
}

template<class Kernel>
void check_usage(Kernel kernel) {
    cudaFuncAttributes attr{};
    int resident=0;
    OK(cudaFuncGetAttributes(&attr,kernel));
    OK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&resident,kernel,256,0));
    printf("{\"regs\":%d,\"local\":%zu,\"resident\":%d}\n",attr.numRegs,attr.localSizeBytes,resident);
    assert(!attr.localSizeBytes && resident>=2);
}

int main() {
    check_usage(ple_conv<false,true>);
    check_usage(ple_conv<true,true>);
    for(int m:{1,2,3,4,7,8,9,10,11,15,16,17,23,24,25,31,32,33,47,48,49,63,64,65,95,96,97,127,128,129,255,256,512,1023,1024,2047,2048}) trial({m});
    for(int n:{1,4,8}) trial(std::vector<int>(32,n),true);
    trial(std::vector<int>(4,12));
    trial(std::vector<int>(8,64));
    trial({1,8,15,16,17,31,64,275},false,true);
    trial({1,3,2},false,true);
    trial({1,2,3,4,5,6,7,8},false,true);
    trial({64,111,102,13,16,53,68,84,34},false,true);
    std::vector<int> skewed(64,1);
    skewed[32]=1985;
    trial(skewed,false,true);
    OK(cudaDeviceSynchronize());
}
