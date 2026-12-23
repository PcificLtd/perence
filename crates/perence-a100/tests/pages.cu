#include "../kernels/pages.cuh"
#include <cassert>
#include <cstdio>
#include <chrono>
#include <vector>

__global__ void store(unsigned *p,unsigned x) {
    p[0]=x;
}

template<class F> void invalid(F f) {
    try { f(); }
    catch (const std::runtime_error &) { return; }
    assert(false);
}

void test_work() {
    constexpr int vocab=248320,vision=7680;
    constexpr size_t MiB=1ull<<20;
    WorkMemory<vocab,vision> w;
    w.init(1<<20,8192,608,512);
    assert(w.logits && w.images && w.convolutions && w.raw);
    int first=0;
    w.pages(&first,1);
    assert(w.mapped()<=160*MiB && w.reserved()>=1200*MiB && w.reserved()<=1330*MiB);
    auto touch=[](void *p,size_t end) {
        auto *v=static_cast<unsigned char*>(p)+end-1;
        assert(cudaMemset(v,91,1)==cudaSuccess);
        unsigned char value{};
        assert(cudaMemcpy(&value,v,1,cudaMemcpyDeviceToHost)==cudaSuccess && value==91);
    };
    auto before=w.mapped();
    w.forward(1,512,1,0);
    w.propose(7);
    w.forward(8,512,8,8);
    assert(w.mapped()==before);
    int ids[]={0,64,4095};
    w.pages(ids,2);
    touch(w.raw,128ull*10*256*8*2);
    touch(w.convolutions,8ull*30*8192*4);
    touch(w.logits,8ull*vocab*4);
    cudaStream_t stream;
    cudaGraph_t graph;
    cudaGraphExec_t exec;
    assert(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking)==cudaSuccess);
    assert(cudaStreamBeginCapture(stream,cudaStreamCaptureModeThreadLocal)==cudaSuccess);
    auto *last=reinterpret_cast<unsigned*>(w.logits)+8*vocab-1;
    store<<<1,1,0,stream>>>(last,0x2c5449);
    assert(cudaStreamEndCapture(stream,&graph)==cudaSuccess);
    assert(cudaGraphInstantiate(&exec,graph,0)==cudaSuccess);
    for(int i=0;i<3;i++) {
        if(i==1) {
            w.forward(8192,262144,0,0);
            touch(w.logits,attention_words(1<<20,8192)*4);
            touch(w.logits,delta_bytes(8192));
            touch(w.logits,a100_experts_bytes(8192));
            w.forward(608,262144,608,512);
            touch(w.convolutions,512ull*30*8192*4);
            touch(w.logits,608ull*vocab*4);
            w.propose(448);
            touch(w.logits,448ull*vocab*4);
            w.pages(ids+2,1);
            touch(w.raw,160*MiB);
            w.image(4096,7168);
            touch(w.images,64*MiB);
            touch(w.logits,4096ull*vision*4);
            assert(w.mapped()==w.reserved());
        } else w.forward(8,512,8,8);
        assert(cudaMemset(last,0,4)==cudaSuccess);
        assert(cudaGraphLaunch(exec,stream)==cudaSuccess);
        assert(cudaStreamSynchronize(stream)==cudaSuccess);
        unsigned value=0;
        assert(cudaMemcpy(&value,last,4,cudaMemcpyDeviceToHost)==cudaSuccess && value==0x2c5449);
    }
    assert(cudaGraphExecDestroy(exec)==cudaSuccess);
    assert(cudaGraphDestroy(graph)==cudaSuccess);
    assert(cudaStreamDestroy(stream)==cudaSuccess);
    invalid([&]{w.forward(512,512,0,513);});
    invalid([&]{w.forward(609,512,609,0);});
    invalid([&]{w.image(4096,7169);});
    invalid([&]{w.forward(1,0,1,0);});
    invalid([&]{w.forward(8193,512,1,0);});
    invalid([&]{w.propose(0);});
    invalid([&]{w.propose(449);});
    int bad=4096;
    invalid([&]{w.pages(&bad,1);});
    WorkMemory<vocab,vision> tiny;
    tiny.init(256,8,8,0);
    assert(!tiny.convolutions);
    tiny.pages(ids,1);
    touch(tiny.raw,10ull*256*8*2);
    invalid([&]{tiny.pages(ids+1,1);});
    invalid([&]{tiny.forward(8,64,8,8);});
    tiny.forward(1,64,1,0);
    tiny.image(4096,0);
    touch(tiny.logits,4096ull*vision*4);
    printf("{\"work_start\":%zu,\"work_peak\":%zu,\"work_reserved\":%zu}\n",
           before,w.mapped(),w.reserved());
}

template<class M> void test_burst(size_t bytes) {
    M memory;
    auto *p=reinterpret_cast<unsigned char*>(memory.init(76));
    for(int i=64;i<76;i++) {
        assert(memory.acquire(i));
        memory.release(i);
    }
    auto size=memory.mapped();
    assert(size==12*bytes && memory.acquire(10));
    assert(memory.mapped()==size+4*bytes);
    auto fill=[&](int i,unsigned char value) {
        assert(cudaMemset(p+(i+1)*bytes-1,value,1)==cudaSuccess);
    };
    auto check=[&](int i,unsigned char expected) {
        unsigned char value=0;
        assert(cudaMemcpy(&value,p+(i+1)*bytes-1,1,cudaMemcpyDeviceToHost)==cudaSuccess && value==expected);
    };
    for(int i=0;i<4;i++) {
        assert(!memory.acquire(10) && !memory.active(8));
        fill(10,53);
        for(int j:{11,8,9}) {
            assert(memory.acquire(j) && !memory.acquire(j));
            fill(j,111);
            check(10,53);
            fill(j,0);
            check(j,0);
            memory.release(j);
        }
        assert(memory.mapped()==size+4*bytes && memory.active(10));
        assert(memory.acquire(8));
        fill(8,33);
        fill(10,0);
        check(8,33);
        memory.release(10);
        assert(!memory.active(10) && memory.active(8));
        fill(8,0);
        check(8,0);
        memory.release(8);
        assert(memory.mapped()==size);
        if(i<3) assert(memory.acquire(10));
    }
    M small;
    small.init(11);
    assert(small.acquire(10) && small.mapped()==3*bytes && small.acquire(9));
    small.release(9);
    small.release(10);
    assert(small.mapped()==3*bytes && small.acquire(8));
    small.release(8);
}

void test_states() {
    constexpr size_t bytes=size_t(30)*32*128*128*sizeof(float);
    assert(vmm80::unit_bytes(bytes,2<<20,true)==bytes);
    assert(vmm80::unit_bytes(bytes,8<<20,false)==size_t(64)<<20);
    invalid([&]{ vmm80::unit_bytes(bytes,0,true); });
    invalid([&]{ vmm80::unit_bytes(bytes,8<<20,true); });
    StateMemory arena;
    invalid([&]{ arena.active(0); });
    invalid([&]{ arena.acquire(0); });
    invalid([&]{ arena.init(0); });
    invalid([&]{ arena.init(129); });
    float *base=arena.init(128);
    invalid([&]{ arena.init(1); });
    assert(arena.reserved()==128*bytes && !arena.mapped() && !arena.high_water());
    for(int slot:{-1,128}) {
        invalid([&]{ arena.acquire(slot); });
        invalid([&]{ arena.active(slot); });
        invalid([&]{ arena.release(slot); });
    }
    invalid([&]{ arena.release(0); });
    std::vector<unsigned char> values(bytes);
    auto addr=[&](int slot){ return base+slot*(bytes/sizeof(float)); };
    auto fill=[&](int slot,int byte){
        assert(cudaMemset(addr(slot),byte,bytes)==cudaSuccess);
        assert(cudaDeviceSynchronize()==cudaSuccess);
    };
    auto check=[&](int slot,int byte){
        assert(cudaMemcpy(values.data(),addr(slot),bytes,cudaMemcpyDeviceToHost)==cudaSuccess);
        assert(std::all_of(values.begin(),values.end(),[=](unsigned char x){ return x==byte; }));
    };
    for(int slot=64;slot<76;slot++) {
        assert(arena.acquire(slot));
        fill(slot,slot+1);
        check(slot,slot+1);
        fill(slot,0);
        arena.release(slot);
        assert(arena.mapped()==size_t(slot-63)*bytes);
    }
    for(int slot=0;slot<8;slot++) {
        assert(arena.acquire(slot));
        fill(slot,0);
        arena.release(slot);
    }
    assert(arena.mapped()==20*bytes && arena.high_water()==20*bytes);
    int slots[]={0,1,31,73,126,127};
    for(int slot:slots) {
        assert(!arena.active(slot));
        assert(arena.acquire(slot)==(slot==31 || slot>=126));
        assert(arena.active(slot) && !arena.acquire(slot));
        fill(slot,slot+1);
    }
    assert(arena.mapped()==26*bytes && arena.high_water()==26*bytes);
    assert(!arena.active(2) && !arena.active(74));
    for(int slot:slots) {
        check(slot,slot+1);
        fill(slot,0);
        arena.release(slot);
        assert(!arena.active(slot));
        invalid([&]{ arena.release(slot); });
    }
    assert(arena.mapped()==20*bytes && arena.high_water()==26*bytes);
    for(int slot:slots) {
        bool clear=arena.acquire(slot);
        assert(clear==(slot==31 || slot>=126));
        if(clear) fill(slot,0);
        check(slot,0);
        arena.release(slot);
    }
    for(int slot=64;slot<76;slot++) {
        assert(!arena.acquire(slot));
        check(slot,0);
        arena.release(slot);
    }
    using Clock=std::chrono::steady_clock;
    for(int first:{0,64,127}) {
        double map=0,unmap=0,clear=0,scrub=0;
        constexpr int count=48;
        for(int i=0;i<count;i++) {
            int slot=first==64 ? first+i%12:first;
            auto a=Clock::now();
            bool fresh=arena.acquire(slot);
            auto b=Clock::now();
            assert(fresh==(slot==127));
            if(fresh) fill(slot,0);
            auto c=Clock::now();
            fill(slot,i+1);
            auto before=Clock::now();
            fill(slot,0);
            auto release=Clock::now();
            arena.release(slot);
            auto d=Clock::now();
            using Us=std::chrono::duration<double,std::micro>;
            map+=Us(b-a).count(); clear+=Us(c-b).count(); scrub+=Us(release-before).count(); unmap+=Us(d-release).count();
        }
        printf("{\"slot\":%d,\"virtual_bytes\":%zu,\"peak_bytes\":%zu,\"retained_bytes\":%zu,"
               "\"acquire_us\":%.3f,\"clear_sync_us\":%.3f,\"scrub_sync_us\":%.3f,\"release_us\":%.3f}\n",
               first,arena.reserved(),arena.high_water(),arena.mapped(),map/count,clear/count,scrub/count,unmap/count);
    }
    StateMemory sparse;
    auto *other=sparse.init(128);
    assert(sparse.acquire(127));
    assert(cudaMemset(other+127*(bytes/sizeof(float)),0,bytes)==cudaSuccess);
    assert(cudaDeviceSynchronize()==cudaSuccess);
    sparse.release(127);
    assert(sparse.mapped()==bytes && !sparse.acquire(127));
    StateMemory tiny;
    tiny.init(1);
    assert(tiny.reserved()==bytes && tiny.acquire(0));
    invalid([&]{ tiny.acquire(1); });
    assert(tiny.mapped()==bytes && !tiny.acquire(0));
}

int main() {
    assert(cudaFree(nullptr)==cudaSuccess);
    size_t free_before,total;
    assert(cudaMemGetInfo(&free_before,&total)==cudaSuccess);
    {
        PageMemory arena;
        auto *base=static_cast<unsigned char*>(arena.init(4096));
        assert(arena.mapped()==0 && arena.reserved()==size_t(20)<<30);
        int physical[]={0,1,63,64,4095},mapped[5]={};
        arena.acquire(physical,mapped,5);
        for(int i=0;i<5;i++) assert(mapped[i]==(physical[i]/64)*640+physical[i]%64);
        assert(arena.mapped()==(size_t(960)<<20));
        arena.acquire(physical,mapped,5);
        assert(arena.mapped()==(size_t(960)<<20));
        cudaStream_t stream;
        cudaGraph_t graph;
        cudaGraphExec_t exec;
        assert(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking)==cudaSuccess);
        auto *end=reinterpret_cast<unsigned*>(base+arena.reserved())-1;
        assert(cudaStreamBeginCapture(stream,cudaStreamCaptureModeThreadLocal)==cudaSuccess);
        store<<<1,1,0,stream>>>(end,0x34ac31);
        assert(cudaStreamEndCapture(stream,&graph)==cudaSuccess);
        assert(cudaGraphInstantiate(&exec,graph,0)==cudaSuccess);
        for(int i=0;i<4;i++){
            arena.acquire(physical+4,mapped,1);
            assert(cudaGraphLaunch(exec,stream)==cudaSuccess);
            assert(cudaStreamSynchronize(stream)==cudaSuccess);
            unsigned x=0;
            assert(cudaMemcpy(&x,end,4,cudaMemcpyDeviceToHost)==cudaSuccess && x==0x34ac31);
            arena.release(physical+4,1);
            assert(arena.mapped()==(size_t(640)<<20));
        }
        assert(cudaGraphExecDestroy(exec)==cudaSuccess);
        assert(cudaGraphDestroy(graph)==cudaSuccess);
        assert(cudaStreamDestroy(stream)==cudaSuccess);
        arena.release(physical+2,2);
        assert(arena.mapped()==(size_t(320)<<20));
        arena.release(physical,2);
        assert(arena.mapped()==(size_t(320)<<20));
        invalid([&]{ arena.release(physical,1); });
        int bad=4096;
        invalid([&]{ arena.acquire(&bad,mapped,1); });
        auto start=std::chrono::steady_clock::now();
        for(int i=0;i<30;i++){
            arena.acquire(physical+3,mapped,1);
            arena.release(physical+3,1);
        }
        double ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count()/30;
        printf("{\"virtual_bytes\":%zu,\"retained_bytes\":%zu,\"map_unmap_ms\":%.4f}\n",arena.reserved(),arena.mapped(),ms);
    }
    {
        IndexMemory index;
        auto *p=static_cast<char*>(index.init(4096));
        assert(index.reserved()==(640ull<<20) && !index.mapped());
        int ids[]={0,1,64,4095},out[4];
        index.acquire(ids,out,4);
        assert(index.mapped()==(30ull<<20));
        assert(cudaMemset(p+index.reserved()-1,1,1)==cudaSuccess);
        assert(cudaDeviceSynchronize()==cudaSuccess);
        index.release(ids,4);
        assert(index.mapped()==(10ull<<20));
    }
    for(int count:{1,7,32,63,64,65,72,127,130,256,4096}) {
        auto span=std::min(count,64);
        std::vector<bool> used(((count+63)/64)*span*10);
        for(int i=0;i<count;i++) {
            int base=vmm80::base_page(i);
            assert(base==(i/64)*640+i%64);
            for(int layer=0;layer<10;layer++) {
                int which=base+span*layer;
                assert(which<int(used.size()) && !used[which]);
                used[which]=true;
            }
        }
    }
    test_states();
    test_burst<StateMemory>(60ull<<20);
    test_burst<DraftMemory>(10ull<<20);
    test_work();
    {
        DraftMemory d;
        auto *p=static_cast<unsigned char*>(d.init(128));
        assert(d.reserved()==(1280ull<<20) && d.mapped()==0);
        assert(d.acquire(127) && !d.acquire(127));
        assert(d.mapped()==(10ull<<20));
        assert(cudaMemset(p+d.reserved()-1,99,1)==cudaSuccess);
        assert(cudaDeviceSynchronize()==cudaSuccess);
        d.release(127);
        invalid([&]{d.release(127);});
        assert(d.acquire(0) && d.mapped()==(20ull<<20));
        invalid([&]{d.acquire(128);});
    }
    {
        ScratchMemory w;
        invalid([&]{w.init(0);});
        invalid([&]{w.init((2ull<<30)+1);});
        w.init((512ull<<20)+1);
        assert(w.reserved()==(576ull<<20) && !w.mapped());
        invalid([&]{w.grow(0);});
        auto *p=static_cast<unsigned char*>(w.grow(1));
        assert(w.mapped()==(64ull<<20));
        assert(cudaMemset(p,71,1)==cudaSuccess);
        assert(w.grow(64ull<<20)==p && w.mapped()==(64ull<<20));
        assert(w.grow((64ull<<20)+1)==p && w.mapped()==(128ull<<20));
        assert(w.grow((512ull<<20)+1)==p && w.mapped()==(576ull<<20));
        assert(w.grow(13)==p && w.mapped()==w.high_water());
        unsigned char value=0;
        assert(cudaMemcpy(&value,p,1,cudaMemcpyDeviceToHost)==cudaSuccess && value==71);
        invalid([&]{w.grow((512ull<<20)+2);});
        invalid([&]{w.grow(size_t(-1));});
    }
    size_t free_after;
    assert(cudaMemGetInfo(&free_after,&total)==cudaSuccess);
    assert(free_after+(8ull<<20)>=free_before);
    PageMemory tiny;
    tiny.init(1);
    int id=0,p;
    tiny.acquire(&id,&p,1);
    assert(p==0 && tiny.mapped()<=(size_t(8)<<20));
}
