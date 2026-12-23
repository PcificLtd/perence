#include "../kernels/linear.cuh"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

static void check(cudaError_t rc, int line) {
    if (rc != cudaSuccess) {
        std::fprintf(stderr, "line %d: %s\n", line, cudaGetErrorString(rc));
        std::exit(1);
    }
}

#define CUDA_OK(op) check((op), __LINE__)

template<class T> struct Device {
    T *ptr;
    size_t count;
    explicit Device(size_t n) : count(n) { CUDA_OK(cudaMalloc(&ptr, n * sizeof(T))); }
    ~Device() { CUDA_OK(cudaFree(ptr)); }
    Device(const Device&) = delete;
    Device& operator=(const Device&) = delete;
    void upload(const std::vector<T>& src) {
        CUDA_OK(cudaMemcpy(ptr, src.data(), count * sizeof(T), cudaMemcpyHostToDevice));
        CUDA_OK(cudaStreamSynchronize(nullptr));
    }
    std::vector<T> download() const {
        std::vector<T> dst(count);
        CUDA_OK(cudaMemcpy(dst.data(), ptr, count * sizeof(T), cudaMemcpyDeviceToHost));
        return dst;
    }
};

struct Dimensions { int m, n, k; };

template<class Launch>
static dim3 captured(cudaStream_t stream, Launch launch, unsigned *threads=nullptr,unsigned *bytes=nullptr) {
    cudaGraph_t graph;
    CUDA_OK(cudaStreamBeginCapture(stream,cudaStreamCaptureModeGlobal));
    CUDA_OK(launch());
    CUDA_OK(cudaStreamEndCapture(stream,&graph));
    size_t count=1;
    cudaGraphNode_t node;
    CUDA_OK(cudaGraphGetNodes(graph,&node,&count));
    if (count!=1) std::exit(7);
    cudaKernelNodeParams p{};
    CUDA_OK(cudaGraphKernelNodeGetParams(node,&p));
    if (threads) *threads=p.blockDim.x;
    if (bytes) *bytes=p.sharedMemBytes;
    cudaGraphExec_t exec;
    CUDA_OK(cudaGraphInstantiate(&exec,graph,0));
    CUDA_OK(cudaGraphLaunch(exec,stream));
    CUDA_OK(cudaStreamSynchronize(stream));
    CUDA_OK(cudaGraphExecDestroy(exec));
    CUDA_OK(cudaGraphDestroy(graph));
    return p.gridDim;
}

static void validate(cudaStream_t stream, Dimensions d) {
    const int m=d.m,n=d.n,k=d.k;
    std::mt19937 rng(m * 512 + n * 23 + k);
    std::uniform_int_distribution<int> unit(-127,127);
    std::vector<int8_t> w(n*k), xq(m*k);
    std::vector<float> x(m*k), ws(n), xs(m);
    for (auto& v: w) v = static_cast<int8_t>(unit(rng));
    for (auto& s: ws) s = (128 + unit(rng)) * 0.000117f;
    for (int row = 0; row < m; ++row) {
        float peak = 0;
        for (int j = 0; j < k; ++j) {
            float v = unit(rng) * (row + 1) * 0.00271f;
            if (row == 1) v = 0;
            if (row == 2) v = j ? (j % 254) - 126.5f : 127.0f;
            if (row == 3) v = j ? -1.0f : 100000.0f;
            if (row == 4) v = -127.f;
            peak = std::max(peak, std::abs(v));
            x[row*k+j] = v;
        }
        xs[row] = peak == 0 ? 1.0f : peak / 127.0f;
        const float inv = 1.0f / xs[row];
        for (int j = 0; j < k; ++j)
            xq[row*k+j] = static_cast<int8_t>(std::nearbyint(x[row*k+j] * inv));
    }
    std::fill_n(w.begin(), k, int8_t(-127));
    Device<int8_t> dw(w.size()), dq(xq.size());
    Device<float> dx(x.size()), dws(n), dxs(m), dy(m*n);
    Device<int32_t> da(m*n);
    dw.upload(w);
    dx.upload(x);
    dws.upload(ws);
    CUDA_OK(a100_linear(stream, dx.ptr, dw.ptr, dws.ptr, dy.ptr, m, n, k, dq.ptr, dxs.ptr, da.ptr));
    CUDA_OK(cudaStreamSynchronize(stream));
    const auto actual_q = dq.download();
    const auto actual_s = dxs.download();
    const auto actual_dots = da.download();
    const auto actual_y = dy.download();
    CUDA_OK(cudaMemsetAsync(dy.ptr, 0xff, m*n*sizeof(float), stream));
    unsigned threads;
    dim3 grid=captured(stream,[&]{
        return a100_linear_q(stream,dq.ptr,dxs.ptr,dw.ptr,dws.ptr,dy.ptr,m,n,k,nullptr);
    },&threads);
    if (m==16 && n==2048 && k==4096 && (threads!=512 || grid.x!=n/16 || grid.y!=1)) {
        std::fprintf(stderr,"output projection needs 16 cooperating warps, grid=%ux%u block=%u\n",grid.x,grid.y,threads);
        std::exit(19);
    }
    if (m==4096 && n==1024 && grid.x<=grid.y) {
        std::fprintf(stderr,"narrow projection does not reuse weights across rows, grid=%ux%u\n",grid.x,grid.y);
        std::exit(12);
    }
    if (m==32 && n==12288 && k==2048 && (grid.x!=n/32 || grid.y!=1)) {
        std::fprintf(stderr,"32 rows must share one pass over 32 columns, grid=%ux%u\n",grid.x,grid.y);
        std::exit(14);
    }
    if (m==96 && n==9216 && grid.x!=2) {
        std::fprintf(stderr,"medium projection needs two row blocks, grid=%ux%u\n",grid.x,grid.y);
        std::exit(15);
    }
    const auto shared_y = dy.download();
    for (int r=0; r<m; ++r) {
        if (actual_s[r] != xs[r]) {
            std::fprintf(stderr,"scale %d/%d %d %d %.9g vs %.9g\n",r,m,n,k,actual_s[r],xs[r]);
            std::exit(2);
        }
        for (int j=0; j<k; ++j) {
            if (actual_q[r*k+j] != xq[r*k+j]) {
                std::fprintf(stderr,"quant %d/%d %d %d [%d] %d vs %d\n",r,m,n,k,j,actual_q[r*k+j],xq[r*k+j]);
                std::exit(2);
            }
        }
        for (int c=0; c<n; ++c) {
            int32_t dot = 0;
            for (int j=0; j<k; ++j) dot += int(xq[r*k+j]) * int(w[c*k+j]);
            float y = float(dot) * (xs[r] * ws[c]);
            if (actual_dots[r*n+c] != dot || actual_y[r*n+c] != y || shared_y[r*n+c] != y) {
                std::fprintf(stderr,"dot %d %d %d [%d,%d] %d vs %d, y %.9g or %.9g vs %.9g\n",
                    m,n,k,r,c,actual_dots[r*n+c],dot,actual_y[r*n+c],shared_y[r*n+c],y);
                std::exit(3);
            }
        }
    }
    if (a100_quantize(stream, dx.ptr, dq.ptr, dxs.ptr, 0, k) != cudaErrorInvalidValue ||
        a100_linear(stream, dx.ptr, dw.ptr, dws.ptr, dy.ptr, m,n,k-1,dq.ptr,dxs.ptr,nullptr) != cudaErrorInvalidValue ||
        a100_linear_q(stream, dq.ptr, dxs.ptr, dw.ptr, dws.ptr, dy.ptr, m,-n,k,nullptr) != cudaErrorInvalidValue ||
        a100_linear_q(stream, dq.ptr, dxs.ptr, dw.ptr, dws.ptr, dy.ptr, m,n,133152,nullptr) != cudaErrorInvalidValue)
        std::exit(4);
}

static void alignment(cudaStream_t stream, int n, int k) {
    constexpr int m = 17;
    Device<float> x(m*k+1), xs(m), y(m*n+2), ws(n+1);
    Device<int8_t> w(n*k+1), q(m*k+2);
    Device<int32_t> acc(m*n+2);
    x.upload(std::vector<float>(x.count,127.f));
    w.upload(std::vector<int8_t>(w.count,-127));
    ws.upload(std::vector<float>(ws.count,1.f/32.f));
    for (int pad: {0,1}) {
        CUDA_OK(cudaMemsetAsync(y.ptr,0,y.count*sizeof(float),stream));
        CUDA_OK(cudaMemsetAsync(q.ptr,0,q.count,stream));
        CUDA_OK(cudaMemsetAsync(acc.ptr,0,acc.count*sizeof(int32_t),stream));
        CUDA_OK(a100_linear(stream,x.ptr+1,w.ptr+pad,ws.ptr+1,y.ptr+1,m,n,k,q.ptr+pad,xs.ptr,acc.ptr+1));
        CUDA_OK(cudaStreamSynchronize(stream));
        auto dots=acc.download();
        auto vals=y.download();
        auto bytes=q.download();
        if (dots.front() || dots.back() || vals.front() || vals.back() || bytes.back() ||
            (pad && bytes.front())) std::exit(5);
        for (int i=1; i<=m*n; ++i)
            if (dots[i]!=-127*127*k || vals[i]!=float(dots[i])/32.f) std::exit(6);
    }
}

static __global__ void verify_scores(const int *dots,const float *xs,const float *ws,const float *y,
                                     int n,int *mismatch) {
    int r=blockIdx.y;
    for(int c=blockIdx.x*blockDim.x+threadIdx.x;c<n;c+=blockDim.x*gridDim.x) {
        int i=r*n+c;
        if(__float_as_uint(y[i])!=__float_as_uint(float(dots[i])*(xs[r]*ws[c])))
            atomicMin(mismatch,i);
    }
}

static void vocabulary(cudaStream_t stream) {
    constexpr int n=248320,k=2048,rows=512;
    Device<int8_t> w(n*k), xq(rows*k);
    Device<float> xs(rows), ws(n), y(rows*n);
    Device<int32_t> dots(rows*n), mismatch(1), tokens(rows+2);
    std::mt19937 rng(8080);
    std::uniform_int_distribution<int> unit(-127,127);
    std::vector<int8_t> q(rows*k), weights(n*k);
    std::vector<float> row_scale(rows), col_scale(n);
    for (auto &v:q) v=int8_t(unit(rng));
    for (auto &v:row_scale) v=(128+unit(rng))*0.000219f;
    for (auto &v:col_scale) v=(128+unit(rng))*0.000331f;
    for (unsigned j=0;j<weights.size();++j) {
        unsigned v=j*0x9e3779b9u;
        weights[j]=int8_t(int((v^(v>>16))%255u)-127);
    }
    std::fill_n(q.begin(),k,int8_t(-127));
    std::fill_n(q.begin()+k,k,int8_t(0));
    std::fill_n(q.begin()+2*k,k,int8_t(127));
    for (int c:{17,n-1}) {
        std::fill_n(weights.begin()+c*k,k,int8_t(-127));
        col_scale[c]=1.f;
    }
    std::fill_n(weights.begin()+(n-32)*k,k,int8_t(127));
    col_scale[n-32]=1.f;
    xq.upload(q);
    w.upload(weights);
    xs.upload(row_scale);
    ws.upload(col_scale);
    size_t tiles=0, columns=0;
    for (int m:{1,4,5,7,8,9,15,16,17,24,31,32,33,40,48,56,64,72,96,112,128,192,193,256,512}) {
        CUDA_OK(cudaMemsetAsync(y.ptr,0xff,m*n*sizeof(float),stream));
        CUDA_OK(cudaMemsetAsync(dots.ptr,0xff,m*n*sizeof(int32_t),stream));
        unsigned threads;
        dim3 grid=captured(stream,[&]{
            return a100_linear_q(stream,xq.ptr,xs.ptr,w.ptr,ws.ptr,y.ptr,m,n,k,dots.ptr);
        },&threads);
        if (m==8 && threads!=256) {
            std::fprintf(stderr,"short vocabulary projection needs eight cooperating warps, block=%u\n",threads);
            std::exit(20);
        }
        int bad=m*n;
        CUDA_OK(cudaMemcpyAsync(mismatch.ptr,&bad,sizeof(int),cudaMemcpyHostToDevice,stream));
        verify_scores<<<dim3(128,m),256,0,stream>>>(dots.ptr,xs.ptr,ws.ptr,y.ptr,n,mismatch.ptr);
        CUDA_OK(cudaGetLastError());
        CUDA_OK(cudaMemsetAsync(y.ptr,0xff,m*n*sizeof(float),stream));
        CUDA_OK(a100_linear_q(stream,xq.ptr,xs.ptr,w.ptr,ws.ptr,y.ptr,m,n,k,nullptr));
        verify_scores<<<dim3(128,m),256,0,stream>>>(dots.ptr,xs.ptr,ws.ptr,y.ptr,n,mismatch.ptr);
        CUDA_OK(cudaGetLastError());
        CUDA_OK(cudaMemcpyAsync(&bad,mismatch.ptr,sizeof(int),cudaMemcpyDeviceToHost,stream));
        CUDA_OK(cudaStreamSynchronize(stream));
        if(bad!=m*n) {
            std::fprintf(stderr,"vocabulary m=%d index=%d output changed across execution paths\n",m,bad);
            std::exit(13);
        }
        if (m==8) tiles=size_t(grid.x)*grid.y;
        if (m==64) columns=grid.y;
        if (m==512 && (grid.x!=4 || grid.y!=n/128)) {
            std::fprintf(stderr,"vocabulary rows need 128 by 128 tiles, grid=%ux%u\n",grid.x,grid.y);
            std::exit(10);
        }
        std::vector<float> vals(m*n);
        std::vector<int32_t> acc(m*n);
        CUDA_OK(cudaMemcpy(vals.data(),y.ptr,vals.size()*sizeof(float),cudaMemcpyDeviceToHost));
        CUDA_OK(cudaMemcpy(acc.data(),dots.ptr,acc.size()*sizeof(int32_t),cudaMemcpyDeviceToHost));
        if (m>8) {
            CUDA_OK(cudaMemsetAsync(tokens.ptr,0xff,tokens.count*sizeof(int),stream));
            CUDA_OK(a100_greedy_q(stream,xq.ptr,xs.ptr,w.ptr,ws.ptr,y.ptr,tokens.ptr+1,m));
            CUDA_OK(cudaStreamSynchronize(stream));
            auto ids=tokens.download();
            if (ids.front()!=-1 || ids[m+1]!=-1 || ids[1]!=17 || ids[2]!=0 || ids[3]!=n-32) std::exit(16);
            for (int r=0;r<m;++r) {
                auto first=vals.begin()+r*n;
                int expected=int(std::max_element(first,first+n)-first);
                if (ids[r+1]!=expected) {
                    std::fprintf(stderr,"greedy m=%d row=%d id=%d expected=%d\n",m,r,ids[r+1],expected);
                    std::exit(17);
                }
            }
        }
        for (int r=0;r<m;++r) {
            for (int j=0;j<257;++j) {
                int c=j<16?j:j<32?n-1-(j-16):int(rng()%n);
                int v=0;
                for (int i=0;i<k;++i) v+=int(q[r*k+i])*int(weights[c*k+i]);
                if (acc[r*n+c]!=v || vals[r*n+c]!=float(v)*(row_scale[r]*col_scale[c])) {
                    std::fprintf(stderr,"vocabulary m=%d row=%d col=%d dot=%d expected=%d\n",m,r,c,acc[r*n+c],v);
                    std::exit(8);
                }
            }
        }
    }
    for (float invalid:{NAN,INFINITY,-INFINITY}) {
        CUDA_OK(cudaMemcpyAsync(ws.ptr+n-7,&invalid,sizeof(float),cudaMemcpyHostToDevice,stream));
        for (int m:{9,32,33,64,96,128,193,512}) {
            CUDA_OK(a100_greedy_q(stream,xq.ptr,xs.ptr,w.ptr,ws.ptr,y.ptr,tokens.ptr,m));
            CUDA_OK(cudaStreamSynchronize(stream));
            auto ids=tokens.download();
            if (!std::all_of(ids.begin(),ids.begin()+m,[](int id){return id==-1;})) std::exit(18);
        }
    }
    if (tiles!=n/16) {
        std::fprintf(stderr,"m=8 vocabulary used %zu blocks for %d cooperative 16-column tiles\n",tiles,n/16);
        std::exit(9);
    }
    if (columns!=n/64) {
        std::fprintf(stderr,"m=64 vocabulary used %zu blocks for %d 64-column tiles\n",columns,n/64);
        std::exit(11);
    }
}

static void large_output(cudaStream_t stream) {
    constexpr int m=4096,n=2048,k=4096;
    Device<int8_t> x(m*k),w(n*k);
    Device<float> xs(m),ws(n),y(m*n);
    Device<int> acc(m*n);
    xs.upload(std::vector<float>(m,1.f));
    ws.upload(std::vector<float>(n,1.f));
    CUDA_OK(cudaMemsetAsync(x.ptr,-127,x.count,stream));
    CUDA_OK(cudaMemsetAsync(w.ptr,127,w.count,stream));
    unsigned bytes;
    captured(stream,[&]{
        return a100_linear_q(stream,x.ptr,xs.ptr,w.ptr,ws.ptr,y.ptr,m,n,k,acc.ptr);
    },nullptr,&bytes);
    if (bytes!=65536) {
        std::fprintf(stderr,"large output needs two 128-wide stages, shared=%u\n",bytes);
        std::exit(21);
    }
    auto dots=acc.download();
    auto scores=y.download();
    for (int i=0;i<m*n;++i)
        if (dots[i]!=-127*127*k || scores[i]!=float(dots[i])) std::exit(22);
}

static void suite(cudaStream_t stream) {
    const Dimensions cases[] = {
        {1,8,8}, {1,256,8192}, {1,1024,2048}, {2,264,2048}, {3,512,512}, {4,128,4096},
        {5,168,248}, {5,8,131072}, {7,72,256}, {8,256,2048}, {9,72,128}, {12,40,64},
        {15,264,2048}, {16,384,2048}, {17,248,2048}, {31,256,512}, {32,64,512},
        {33,72,64}, {63,520,288}, {64,256,512}, {65,264,512}, {96,16,256},
        {127,128,512}, {128,512,512}, {129,136,256}, {257,264,256}, {513,136,128},
        {1024,256,256}, {2048,128,256}, {19,1024,24}, {8,1032,256}, {16,2056,512},
        {1025,2056,64}, {513,4096,192}, {9,2048,2048}, {11,2048,80}, {128,1024,128},
        {1,9216,2048}, {2,12288,2048}, {3,9216,2048}, {4,12288,2048},
        {1,2048,4096}, {2,2048,4096}, {3,2048,4096}, {4,2048,4096},
        {2,256,8192}, {4,256,8192}, {8,256,8192}, {8,2048,4096},
        {16,2048,4096}, {32,256,8192}, {33,256,8192}, {64,256,8192},
        {7,12288,2048}, {8,9216,2048}, {14,8200,512}, {10,128,512},
        {32,264,2048}, {3,264,512}, {4,2048,512}, {4,512,2048},
        {512,1032,64}, {1025,4096,64}, {513,8200,192}, {256,2056,320},
        {1,2048,512}, {2,2048,512}, {3,256,8192}, {2,512,2048}, {3,512,2048}, {8,16400,64},
        {1026,1024,64}, {64,32768,64}, {1,80,96}, {4,72,80}, {21,168,96},
        {16,9216,2048}, {24,9216,2048}, {32,12288,2048}, {24,2048,4096}, {32,2048,4096},
        {5,2048,4096}, {9,2048,4096}, {15,2048,4096}, {17,2048,4096}, {31,2048,4096},
        {5,12288,2048}, {9,9216,2048}, {15,12288,2048}, {13,32768,2048}, {27,32768,2048},
        {39,2056,128}, {64,2048,4096}, {72,2056,384}, {96,2048,4096}, {112,2056,384},
        {128,2056,128}, {129,2056,128}, {169,2056,192}, {513,2056,128}, {255,8192,128},
        {256,256,8192}, {128,1024,2048}, {512,512,2048}, {2048,256,128}, {4096,1024,128},
        {96,8192,128}, {96,9216,128}, {128,8192,128}, {192,6144,128}, {512,12288,128},
        {513,12288,128}, {17,8208,2048}, {19,8192,2048}, {96,12288,128},
        {4096,1024,2048}, {2048,2048,512}
    };
    large_output(stream);
    alignment(stream,136,512);
    alignment(stream,8192,2048);
    for (auto d : cases) validate(stream,d);
    vocabulary(stream);
    std::printf("{\"linear_exact_cases\":%zu}\n", std::size(cases));
}

static __global__ void fill_weights(int8_t *w, size_t total) {
    for (size_t i = size_t(blockIdx.x)*blockDim.x+threadIdx.x; i<total; i+=blockDim.x*gridDim.x) {
        unsigned v = unsigned(i)*0x9e3779b9u;
        v ^= v >> 16;
        w[i] = static_cast<int8_t>(int(v % 255u)-127);
    }
}

static void benchmark(cudaStream_t stream, Dimensions d) {
    const auto [m,n,k] = d;
    size_t w_bytes = size_t(n)*k;
    const int copies = std::clamp(int((128u*1024*1024+w_bytes-1)/w_bytes),1,512);
    Device<int8_t> dw(copies*w_bytes), dq(size_t(m)*k);
    Device<float> dx(size_t(m)*k), dws(n), dxs(m), dy(size_t(m)*n);
    std::vector<float> x(size_t(m)*k), ws(n);
    std::mt19937 rng(42);
    std::normal_distribution<float> norm(0,1);
    for (auto& v : x) v = norm(rng);
    for (auto& v : ws) v = (1.0f+std::abs(norm(rng)))*0.0005f;
    dx.upload(x);
    dws.upload(ws);
    fill_weights<<<2048,256,0,stream>>>(dw.ptr,dw.count);
    CUDA_OK(cudaGetLastError());
    CUDA_OK(cudaStreamSynchronize(stream));
    cudaGraph_t graph;
    cudaGraphExec_t exec;
    CUDA_OK(cudaStreamBeginCapture(stream,cudaStreamCaptureModeGlobal));
    for (int t=0; t<copies; ++t)
        CUDA_OK(a100_linear(stream,dx.ptr,dw.ptr+t*w_bytes,dws.ptr,dy.ptr,m,n,k,dq.ptr,dxs.ptr,nullptr));
    CUDA_OK(cudaStreamEndCapture(stream,&graph));
    CUDA_OK(cudaGraphInstantiate(&exec,graph,0));
    cudaEvent_t begin, end;
    CUDA_OK(cudaEventCreate(&begin));
    CUDA_OK(cudaEventCreate(&end));
    for (int i=0; i<3; ++i) CUDA_OK(cudaGraphLaunch(exec,stream));
    std::array<float,31> samples;
    for (auto &us : samples) {
        CUDA_OK(cudaEventRecord(begin,stream));
        CUDA_OK(cudaGraphLaunch(exec,stream));
        CUDA_OK(cudaEventRecord(end,stream));
        CUDA_OK(cudaEventSynchronize(end));
        CUDA_OK(cudaEventElapsedTime(&us,begin,end));
        us *= 1000.f/copies;
    }
    std::sort(samples.begin(),samples.end());
    double med = samples[samples.size()/2];
    std::printf("{\"m\":%d,\"n\":%d,\"k\":%d,\"weight_copies\":%d,\"p50_us\":%.4f,\"p95_us\":%.4f,"
                "\"weight_GBps\":%.3f,\"TOPS\":%.3f}\n",m,n,k,copies,med,samples[29],
                double(w_bytes)/(med*1e3),2.0*m*w_bytes/(med*1e6));
    std::fflush(stdout);
    CUDA_OK(cudaEventDestroy(begin));
    CUDA_OK(cudaEventDestroy(end));
    CUDA_OK(cudaGraphExecDestroy(exec));
    CUDA_OK(cudaGraphDestroy(graph));
}

int main(int argc, char **argv) {
    cudaStream_t stream;
    CUDA_OK(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));
    if (argc==1 || std::strcmp(argv[1],"--check")==0) suite(stream);
    else if (argc==5 && std::strcmp(argv[1],"--shape")==0) {
        Dimensions d{std::atoi(argv[2]),std::atoi(argv[3]),std::atoi(argv[4])};
        if (d.m <= 0 || d.n <= 0 || d.k <= 0 || d.n%8 || d.k%8) return 1;
        benchmark(stream,d);
    } else if (std::strcmp(argv[1],"--bench")==0) {
        for (int m: {1,2,4,8,16,32,64,128,256,512,1024,2048}) {
            constexpr int projections[][2] = {{256,8192}, {2048,4096}, {8192,2048}};
            for (const auto &nk: projections)
                benchmark(stream,{m,nk[0],nk[1]});
            if (m<=16) benchmark(stream,{m,248320,2048});
        }
    } else if (std::strcmp(argv[1],"--tiny")==0) {
        for (int m: {1,2,3,4,6,8,12,16,32,64}) {
            constexpr int matrices[][2] = {{256,8192}, {512,2048}, {1024,2048}, {2048,512}, {2048,4096},
                                           {8192,2048}, {9216,2048}, {12288,2048}};
            for (const auto &nk: matrices) benchmark(stream,{m,nk[0],nk[1]});
            benchmark(stream,{m,248320,2048});
        }
    } else if (std::strcmp(argv[1],"--verify")==0) {
        for (int m: {1,4,5,7,8,9,14,16,21,24,28,32,48,56,64,96,112,128,192,256,512}) {
            constexpr int matrices[][2] = {{9216,2048}, {12288,2048}, {2048,4096}, {32768,2048}, {248320,2048}};
            for (const auto &nk: matrices) benchmark(stream,{m,nk[0],nk[1]});
        }
    } else if (std::strcmp(argv[1],"--prefill")==0) {
        for (int m: {128,256,512,1024,2048,4096}) {
            constexpr int matrices[][2] = {{256,8192}, {512,2048}, {1024,2048}, {2048,512}, {2048,4096},
                                           {8192,2048}, {9216,2048}, {12288,2048}};
            for (const auto &nk: matrices) benchmark(stream,{m,nk[0],nk[1]});
        }
    } else return 1;
    CUDA_OK(cudaStreamDestroy(stream));
    return 0;
}
