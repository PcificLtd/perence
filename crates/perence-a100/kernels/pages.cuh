#pragma once
#include <cuda.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <array>
#include <cstdint>
#include <stdexcept>
#include "attention.cuh"
#include "delta.cuh"
#include "target.cuh"

namespace vmm80 {

#ifdef PERENCE_HOPPER
constexpr int max_pages=4096+64;
#else
constexpr int max_pages=4096;
#endif
constexpr int index_units=(max_pages*10+4095)/4096;

__host__ __device__ constexpr int base_page(int page) {
    return (page&~63)*10+(page&63);
}

inline size_t unit_bytes(size_t bytes,size_t granularity,bool contiguous) {
    if(!granularity || (contiguous && bytes%granularity))
        throw std::runtime_error("incompatible GPU mapping granularity");
    return (bytes+granularity-1)/granularity*granularity;
}

template<size_t Bytes,int Span,int Capacity,int Keep,int Extra=0,int Burst=1>
class Pool {
    static_assert(Span>=1 && Span<=64 && Capacity%Span==0);
    static_assert(Burst==1 || (Span==1 && Keep%Burst==0 && 64%Burst==0));
    CUdeviceptr base{};
    CUmemAllocationProp prop{};
    CUmemAccessDesc access{};
    int count{},cached{};
    size_t unit{},live{},peak{};
    std::array<uint64_t,Capacity/Span> used{};
    struct Mapping {int units; bool retained;};
    std::array<Mapping,Capacity/Span> resident{};

    static void require(CUresult code) {
        if(code==CUDA_SUCCESS) return;
        const char *reason=nullptr;
        cuGetErrorString(code,&reason);
        throw std::runtime_error(reason?reason:"GPU virtual memory allocation failed");
    }

    void bind(int block,int units=1) {
        CUdeviceptr address=base+block*unit;
        size_t bytes=units*unit;
        CUmemGenericAllocationHandle handle;
        require(cuMemCreate(&handle,bytes,&prop,0));
        CUresult result=cuMemMap(address,bytes,0,handle,0);
        CUresult released=cuMemRelease(handle);
        require(result);
        result=released==CUDA_SUCCESS?cuMemSetAccess(address,bytes,&access,1):released;
        if(result!=CUDA_SUCCESS) {
            cuMemUnmap(address,bytes);
            require(result);
        }
        bool keep=block<Keep;
        if(!keep && cached+units<=Extra) {
            cached+=units;
            keep=true;
        }
        resident[block]={units,keep};
        live+=bytes;
        peak=std::max(peak,live);
    }

    struct Address {int block,units; uint64_t mask;};

    Address locate(int page) const {
        if(page<0 || page>=count) throw std::runtime_error("invalid GPU page");
        int width=page>=Keep && page<64 ? Burst : 1;
        int block=(page/Span/width)*width;
        return {block,std::min(width,count-block),uint64_t(1)<<(page-block*Span)};
    }

protected:
    void *reserve(int pages,size_t bytes=Bytes) {
        if(base || pages<=0 || pages>Capacity) throw std::runtime_error("invalid physical page count");
        prop.type=CU_MEM_ALLOCATION_TYPE_PINNED;
        prop.location.type=CU_MEM_LOCATION_TYPE_DEVICE;
        prop.location.id=0;
        access.location=prop.location;
        access.flags=CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
        size_t granularity=0;
        require(cuMemGetAllocationGranularity(&granularity,&prop,CU_MEM_ALLOC_GRANULARITY_MINIMUM));
        unit=unit_bytes(bytes*std::min(Span,pages),granularity,pages>Span);
        require(cuMemAddressReserve(&base,size_t((pages+Span-1)/Span)*unit,0,0,0));
        count=pages;
        return reinterpret_cast<void*>(base);
    }

    void extend(size_t bytes) {
        if(bytes>live) bind(live/unit,(bytes-live+unit-1)/unit);
    }

    bool active(int page) const {
        auto a=locate(page);
        return used[a.block]&a.mask;
    }

    bool acquire(int page) {
        auto [block,units,mask]=locate(page);
        bool fresh=!resident[block].units;
        if(fresh) bind(block,units);
        bool initialize=fresh || (units>1 && !(used[block]&mask));
        used[block]|=mask;
        return initialize;
    }

    void release(int page) {
        auto [block,units,mask]=locate(page);
        if(!(used[block]&mask)) throw std::runtime_error("duplicate GPU page release");
        if(!resident[block].retained && used[block]==mask) {
            size_t bytes=units*unit;
            require(cuMemUnmap(base+block*unit,bytes));
            resident[block]={};
            live-=bytes;
        }
        used[block]&=~mask;
    }

public:
    Pool()=default;
    Pool(const Pool&)=delete;
    Pool &operator=(const Pool&)=delete;
    ~Pool() {
        if(!base) return;
        for(int i=0;i<int(resident.size());i++)
            if(resident[i].units) cuMemUnmap(base+i*unit,resident[i].units*unit);
        cuMemAddressFree(base,reserved());
    }

    size_t reserved() const {return size_t((count+Span-1)/Span)*unit;}
    size_t mapped() const {return live;}
    size_t high_water() const {return peak;}
};

}

template<int Width>
class PageGroup:public vmm80::Pool<size_t(10)*256*Width*2,64,vmm80::max_pages,1> {
    using Base=vmm80::Pool<size_t(10)*256*Width*2,64,vmm80::max_pages,1>;
public:
    void *init(int pages) {return Base::reserve(pages);}

    void acquire(const int *ids,int *offsets,int n) {
        for(int i=0;i<n;i++) {
            Base::acquire(ids[i]);
            if(offsets) offsets[i]=vmm80::base_page(ids[i]);
        }
    }

    void release(const int *ids,int n) {
        for(int i=0;i<n;i++) Base::release(ids[i]);
    }
};

using IndexMemory=PageGroup<32>;

template<class T,size_t Bytes>
class SlotMemory:public vmm80::Pool<Bytes,1,128,8,12,4> {
    using Base=vmm80::Pool<Bytes,1,128,8,12,4>;
public:
    T *init(int slots) {return static_cast<T*>(Base::reserve(slots));}
    using Base::active;
    using Base::acquire;
    using Base::release;
};

using StateMemory=SlotMemory<float,size_t(30)*32*128*128*sizeof(float)>;
using DraftMemory=SlotMemory<void,10ull<<20>;

template<size_t Step,int Max>
class GrowingMemory:public vmm80::Pool<Step,1,Max,Max> {
    void *ptr{};
    size_t limit{};
public:
    void *init(size_t bytes) {
        if(!bytes || bytes>Max*Step) throw std::runtime_error("invalid temporary size");
        ptr=this->reserve((bytes+Step-1)/Step);
        limit=bytes;
        return ptr;
    }

    void *grow(size_t bytes) {
        if(!bytes || bytes>limit) throw std::runtime_error("temporary memory exhausted");
        this->extend(bytes);
        return ptr;
    }
};

class PageMemory:public PageGroup<1024> {
    using Base=PageGroup<1024>;
    GrowingMemory<16ull<<20,vmm80::index_units> factors;
    float *scale{};
    size_t group{},peak{};
public:
    void *init(int pages,bool fp8=false) {
        if(!fp8) return Base::init(pages);
        void *data=Base::reserve(pages,10ull*256*1024);
        group=size_t(std::min(pages,64))*10*256*4*sizeof(float);
        scale=static_cast<float*>(factors.init(((pages+63)/64)*group));
        return data;
    }

    void acquire(const int *ids,int *offsets,int n) {
        Base::acquire(ids,offsets,n);
        if(scale && n>0) factors.grow((*std::max_element(ids,ids+n)/64+1)*group);
        peak=std::max(peak,mapped());
    }

    float *scales() const {return scale;}
    size_t reserved() const {return Base::reserved()+factors.reserved();}
    size_t mapped() const {return Base::mapped()+factors.mapped();}
    size_t high_water() const {return peak;}
};

using ScratchMemory=GrowingMemory<64ull<<20,32>;

template<int Vocab,size_t Vision>
class WorkMemory {
    GrowingMemory<16ull<<20,64> scores;
    GrowingMemory<32ull<<20,16> traces;
    GrowingMemory<8ull<<20,8> pixels;
    GrowingMemory<16ull<<20,vmm80::index_units> keys;
    static constexpr size_t trace=30ull*8192*sizeof(float);
    static constexpr size_t image_bytes=2048*sizeof(float);
    int page_count{},chunk{},limit{},verified{};
    size_t group{};

    static size_t compute(int m,int span,int outputs) {
        return std::max({size_t(outputs)*Vocab*sizeof(float),attention_words(span,m)*sizeof(float),
                         q4::experts::bytes(m),delta_bytes(m)});
    }

public:
    float *logits{},*images{},*convolutions{};
    BF *raw{};

    void init(int capacity,int rows,int outputs,int verify) {
        if(capacity<256 || capacity>vmm80::max_pages*256 || capacity%256 || rows<1 || rows>8192 ||
           outputs<1 || outputs>rows || outputs>1024 || verify<0 || verify>outputs || verify>512 || verify%8)
            throw std::runtime_error("invalid work shape");
        page_count=capacity/256;
        chunk=rows;
        limit=outputs;
        verified=verify;
        group=size_t(std::min(page_count,64))*256*10*raw_width*sizeof(BF);
        raw=static_cast<BF*>(keys.init(group*((page_count+63)/64)));
        logits=static_cast<float*>(scores.init(std::max(compute(rows,std::min(capacity,1<<20),outputs),4096*Vision*sizeof(float))));
        images=static_cast<float*>(pixels.init(8192*image_bytes));
        constexpr size_t initial=64ull<<20;
        static_assert(4096*Vision*sizeof(float)>=initial);
        scores.grow(initial);
        pixels.grow(1);
        if(verify) {
            convolutions=static_cast<float*>(traces.init(verify*trace));
            traces.grow(std::min(initial,verify*trace));
        }
    }

    void pages(const int *ids,int n) {
        int last=0;
        for(int i=0;i<n;++i) {
            if(unsigned(ids[i])>=unsigned(page_count)) throw std::runtime_error("invalid index page");
            last=std::max(last,ids[i]);
        }
        keys.grow((last/64+1)*group);
    }

    void forward(int m,int stride,int outputs,int verify) {
        if(m<1 || m>chunk || stride<1 || stride>std::min(page_count,4096)*64 || outputs<0 ||
           outputs>limit || verify<0 || verify>verified || verify>m)
            throw std::runtime_error("invalid workspace request");
        scores.grow(compute(m,stride*4,outputs));
        if(verify) traces.grow(verify*trace);
    }

    void propose(int n) {
        if(n<1 || n>verified/8*7) throw std::runtime_error("invalid proposal count");
        scores.grow(size_t(n)*Vocab*sizeof(float));
    }

    void image(int patches,int offset) {
        if(patches<1 || patches>4096 || patches%4 || offset<0 || offset>8192-patches/4)
            throw std::runtime_error("invalid image workspace");
        scores.grow(patches*Vision*sizeof(float));
        pixels.grow((offset+patches/4)*image_bytes);
    }

    size_t mapped() const {return scores.mapped()+traces.mapped()+pixels.mapped()+keys.mapped();}
    size_t reserved() const {return scores.reserved()+traces.reserved()+pixels.reserved()+keys.reserved();}
};
