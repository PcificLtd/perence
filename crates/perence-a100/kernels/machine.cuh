#pragma once

#include <cublas_v2.h>
#include <algorithm>
#include <thread>
#include <atomic>
#include <cstring>
#include <cerrno>
#include <exception>
#include <limits>
#include <system_error>
#include <unistd.h>
#include <memory>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>
#include "attention.cuh"
#include "block.cuh"
#include "hyper.cuh"
#include "target.cuh"

inline void check(cudaError_t rc) {
    if (rc!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(rc));
}

inline void check(cublasStatus_t rc) {
    if (rc!=CUBLAS_STATUS_SUCCESS) throw std::runtime_error(cublasGetStatusString(rc));
}

struct Entry {
    const char *name;
    size_t offset,bytes,width;
    int kind;
};

struct Matrix {
    const int8_t *w;
    const float *scale;
    int n,k;
};

struct HC {
    const BF *norm,*down,*up,*inject;
};

struct Layer {
    HC attn,mlp;
    Matrix qkv,out,gu,down,shared_gu,shared_down;
    const BF *ab,*conv,*decay,*dt,*norm;
    const BF *qn,*kn,*index,*iqn,*ikn;
    const BF *router,*shared;
};

struct Device {
    cudaStream_t stream{};
    cublasHandle_t handle{};
    int slots{},chunk{},capacity{};
    std::vector<void*> buffers;
    std::unordered_map<std::string,Entry> tensors;
    uint8_t *weights{};
    BF *bf_input{};
    int8_t *xq{};
    float *xs{};
    size_t total_bytes{};

    Device()=default;
    Device(const Device&)=delete;
    Device& operator=(const Device&)=delete;
    ~Device() {
        if(stream) cudaStreamSynchronize(stream);
        if(handle) cublasDestroy(handle);
        for(void *p:buffers) cudaFree(p);
        if(stream) cudaStreamDestroy(stream);
    }

    template<class T> T *alloc(size_t count) {
        T *p=nullptr;
        check(cudaMalloc(&p,count*sizeof(T)));
        buffers.push_back(p);
        total_bytes+=count*sizeof(T);
        return p;
    }

#ifdef PERENCE_HOPPER
    static constexpr size_t upload_step=1536u<<10;
    static constexpr int upload_lanes=10;
    static constexpr unsigned host_flags=cudaHostAllocWriteCombined;
#else
    static constexpr size_t upload_step=4ull<<20;
    static constexpr int upload_lanes=4;
    static constexpr unsigned host_flags=cudaHostAllocDefault;
#endif
    static constexpr size_t staging_bytes=2*upload_lanes*upload_step;

    template<class Read>
    static void read_exact(int fd,size_t offset,uint8_t *buffer,size_t len,Read read) {
        while(len) {
            ssize_t n=read(fd,buffer,len,offset);
            if(n<0) {
                int error=errno;
                if(error==EINTR) continue;
                throw std::system_error(error,std::generic_category(),"read weight image");
            }
            if(!n) throw std::runtime_error("truncated weight image");
            offset+=size_t(n);
            buffer+=n;
            len-=size_t(n);
        }
    }

    template<class Setup>
    void upload(int fd,size_t offset,size_t bytes,Setup setup) {
        constexpr auto limit=size_t(std::numeric_limits<off_t>::max());
        if(fd<0 || !bytes || offset>limit || bytes>limit-offset)
            throw std::invalid_argument("invalid weight image range");
        weights=alloc<uint8_t>(bytes);
        uint8_t *staging=nullptr;
        check(cudaHostAlloc(&staging,staging_bytes,host_flags));
        std::thread threads[upload_lanes];
        std::exception_ptr errors[upload_lanes+1];
        std::atomic<size_t> cursor{0};
        auto fail=[&](int lane) {
            cursor.store(bytes,std::memory_order_relaxed);
            errors[lane]=std::current_exception();
        };
        auto run=[&](int lane) {
            cudaStream_t streams[2]{};
            try {
                for(auto &s:streams) check(cudaStreamCreateWithFlags(&s,cudaStreamNonBlocking));
                for(int slot=0;;slot^=1) {
                    size_t i=cursor.fetch_add(upload_step,std::memory_order_relaxed);
                    if(i>=bytes) break;
                    auto *buffer=staging+(2*lane+slot)*upload_step;
                    auto copy=streams[slot];
                    check(cudaStreamSynchronize(copy));
                    size_t len=std::min(bytes-i,upload_step);
                    read_exact(fd,offset+i,buffer,len,pread);
                    check(cudaMemcpyAsync(weights+i,buffer,len,cudaMemcpyHostToDevice,copy));
                }
            } catch(...) {fail(lane);}
            for(auto s:streams) if(s) {
                auto sync=cudaStreamSynchronize(s);
                auto destroy=cudaStreamDestroy(s);
                try { check(sync); check(destroy); }
                catch(...) { if(!errors[lane]) fail(lane); }
            }
        };
        try {
            for(int j=0;j<upload_lanes;j++) threads[j]=std::thread(run,j);
            setup();
        } catch(...) {fail(upload_lanes);}
        for(auto &t:threads) if(t.joinable()) t.join();
        auto rc=cudaFreeHost(staging);
        for(auto &error:errors) if(error) std::rethrow_exception(error);
        check(rc);
    }

    void init_math() {
        check(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));
        check(cublasCreate(&handle));
        check(cublasSetStream(handle,stream));
        check(cublasSetWorkspace(handle,alloc<uint8_t>(32<<20),32<<20));
    }

    template<class Setup>
    void init(int fd,size_t offset,size_t bytes,const Entry *entries,int count,int n,int pages,int m,Setup setup) {
        cudaDeviceProp props;
        check(cudaGetDeviceProperties(&props,0));
#ifdef PERENCE_HOPPER
        if(props.major!=9 || props.minor!=0 || props.multiProcessorCount!=132 ||
           props.totalGlobalMem<(78ull<<30) || !strstr(props.name,"H100 80GB HBM3"))
            throw std::runtime_error("requires an entire H100 SXM 80GB HBM3");
#else
        if(props.major!=8 || props.minor!=0 || props.multiProcessorCount!=108 ||
           props.totalGlobalMem<(78ull<<30) || !strstr(props.name,"A100-SXM4-80GB"))
            throw std::runtime_error("requires an entire A100-SXM4-80GB");
#endif
        slots=n;
        capacity=pages*256;
        chunk=m;
        for(int i=0;i<count;i++) {
            const Entry &v=entries[i];
            if(v.offset>bytes || v.bytes>bytes-v.offset) throw std::runtime_error("weight outside image");
            auto entry=v;
            entry.name=nullptr;
            if(!tensors.emplace(v.name,entry).second) throw std::runtime_error("duplicate tensor");
        }
        upload(fd,offset,bytes,[&] {
            init_math();
            bf_input=alloc<BF>(size_t(m)*10240);
            xq=alloc<int8_t>(size_t(m)*8192);
            xs=alloc<float>(m);
            setup();
        });
    }

    const uint8_t *get(const std::string &name,int kind,size_t bytes,size_t width=0) const {
        auto it=tensors.find(name);
        if(it==tensors.end() || it->second.kind!=kind || it->second.bytes!=bytes ||
           (width && it->second.width!=width)) throw std::runtime_error("bad tensor "+name);
        return weights+it->second.offset;
    }

    const BF *bf(const std::string &name,size_t count) const {
        return reinterpret_cast<const BF*>(get(name,1,2*count));
    }

    Matrix matrix(const std::string &name,int n,int k) const {
        return {reinterpret_cast<const int8_t*>(get(name,q4::weight_kind,size_t(n)*k,k)),
                reinterpret_cast<const float*>(get(name+".scale",2,4ull*n)),n,k};
    }

    Matrix append(Matrix a,Matrix b) const {
        if(a.k!=b.k || b.w!=a.w+size_t(a.k)*a.n || b.scale!=a.scale+a.n)
            throw std::runtime_error("noncontiguous projections");
        a.n+=b.n;
        return a;
    }

    HC hyper(const std::string &name,bool inject=true) const {
        return {bf(name+"hc_norm.weight",8192),bf(name+"input_mix_weight_down.weight",256*8192),
                bf(name+"input_mix_weight_up.weight",8192*256),
                inject?bf(name+"block_inject_weight.weight",4*8192):nullptr};
    }

    Layer layer(int i) const {
        auto name="model.language_model.layers."+std::to_string(i)+".";
        Layer l{};
        l.attn=hyper(name+"attn_hyper_connection.");
        l.mlp=hyper(name+"mlp_hyper_connection.");
        l.router=bf(name+"mlp.gate.weight",256*2048);
        l.shared=bf(name+"mlp.shared_expert_gate.weight",2048);
        l.gu=matrix(name+"mlp.experts.gate_up_proj",256*1024,2048);
        l.down=matrix(name+"mlp.experts.down_proj",256*2048,512);
        l.shared_gu=append(matrix(name+"mlp.shared_expert.gate_proj.weight",512,2048),
                           matrix(name+"mlp.shared_expert.up_proj.weight",512,2048));
        l.shared_down=matrix(name+"mlp.shared_expert.down_proj.weight",2048,512);
        if(i%4==3) {
            name+="self_attn.";
            l.qkv=append(append(matrix(name+"q_proj.weight",8192,2048),
                                matrix(name+"k_proj.weight",512,2048)),matrix(name+"v_proj.weight",512,2048));
            l.out=matrix(name+"o_proj.weight",2048,4096);
            l.qn=bf(name+"q_norm.weight",256);
            l.kn=bf(name+"k_norm.weight",256);
            l.index=bf(name+"indexer.index_qk_proj.weight",640*2048);
            l.iqn=bf(name+"indexer.q_layernorm.weight",128);
            l.ikn=bf(name+"indexer.k_layernorm.weight",128);
        } else {
            name+="linear_attn.";
            l.qkv=append(matrix(name+"in_proj_qkv.weight",8192,2048),matrix(name+"in_proj_z.weight",4096,2048));
            l.out=matrix(name+"out_proj.weight",2048,4096);
            l.ab=bf(name+"in_proj_a.weight",32*2048);
            if(l.ab+32*2048!=bf(name+"in_proj_b.weight",32*2048)) throw std::runtime_error("noncontiguous decay");
            l.conv=bf(name+"conv1d.weight",8192*4);
            l.decay=bf(name+"A_log",32);
            l.dt=bf(name+"dt_bias",32);
            l.norm=bf(name+"norm.weight",128);
        }
        return l;
    }

    void gemm(const float *x,const BF *w,float *y,int m,int n,int k) {
        if(a100_bf_small(stream,x,w,y,m,n,k,bf_input)) return;
        to_bf16<<<(m*k+1023)/1024,256,0,stream>>>(x,bf_input,m*k);
        gemm_bf(bf_input,w,y,m,n,k);
    }

    void gemm_bf(const BF *x,const BF *w,float *y,int m,int n,int k) {
        const float a=1.f,b=0.f;
        check(cublasGemmEx(handle,CUBLAS_OP_T,CUBLAS_OP_N,n,m,k,&a,w,CUDA_R_16BF,k,
                           x,CUDA_R_16BF,k,&b,y,CUDA_R_32F,n,CUBLAS_COMPUTE_32F,CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    }

    void linear(const float *x,const Matrix &w,float *y,int m) {
        check(q4::quantize(stream,x,xq,xs,m,w.k));
        check(q4::linear_q(stream,xq,xs,w.w,w.scale,y,m,w.n,w.k));
    }
};
