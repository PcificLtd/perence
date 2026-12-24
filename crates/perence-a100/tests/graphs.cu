#include <cuda_runtime.h>
#include <cassert>
#include <cstdio>
#include <stdexcept>

void check(cudaError_t result){
    if(result!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(result));
}

#include <atomic>
#include <thread>
#include <future>
#include <vector>

static std::thread::id submitting;
static std::promise<void> building,release_build;
static std::atomic<bool> parallel{false};
static std::atomic<int> compilations{},foreground{},retired{};
static std::atomic<bool> fail_next{};

cudaError_t observe(cudaGraphExec_t *exec,cudaGraph_t graph,unsigned long long flags){
    if(std::this_thread::get_id()==submitting) ++foreground;
    if(fail_next.exchange(false)) return cudaErrorMemoryAllocation;
    if(submitting!=std::thread::id{} && ++compilations==1) {
        bool worker=std::this_thread::get_id()!=submitting;
        parallel.store(worker);
        building.set_value();
        if(worker) release_build.get_future().wait();
    }
    return cudaGraphInstantiate(exec,graph,flags);
}

cudaError_t retire(cudaGraphExec_t exec) {
    if(std::this_thread::get_id()==submitting) ++retired;
    return cudaGraphExecDestroy(exec);
}

#define cudaGraphExecDestroy retire
#define cudaGraphInstantiate observe
#include "../kernels/graphs.cuh"
#undef cudaGraphInstantiate
#undef cudaGraphExecDestroy

__global__ void add(int *x,int k){
    *x+=k;
}

int main(){
    cudaStream_t s;
    check(cudaStreamCreateWithFlags(&s,cudaStreamNonBlocking));
    int *value;
    check(cudaMalloc(&value,sizeof(int)));
    check(cudaMemsetAsync(value,0,sizeof(int),s));
    int calls=0,total=0;
    {
        Graphs<2> plans;
        auto submit=[&](int k) {
            total+=k;
            plans.run(s,k,[&]{
                ++calls;
                add<<<1,1,0,s>>>(value,k);
            });
        };
        for(int k:{1,1,1,2,2,3,4,1,2}) submit(k);
        assert(calls==6);
        submit(3);
        submit(3);
        assert(calls==7);
        submit(2);
        assert(calls==7);
        submit(1);
        assert(calls==8);
        try{
            plans.run(s,1,[&]{throw std::invalid_argument("intentional capture failure");});
            return 1;
        }catch(const std::invalid_argument&){}
        submit(1);
        submit(1);
        assert(calls==9);
    }
    {
        submitting=std::this_thread::get_id();
        Graphs<2,true> plans;
        std::vector<cudaStreamCaptureStatus> stages;
        auto emit=[&]{
            cudaStreamCaptureStatus status;
            check(cudaStreamIsCapturing(s,&status));
            stages.push_back(status);
            add<<<1,1,0,s>>>(value,8);
        };
        plans.run(s,8,emit);
        plans.run(s,8,emit);
        building.get_future().wait();
        assert(parallel.load());
        plans.run(s,8,emit);
        assert(plans.replays==0);
        plans.run(s,9,emit);
        plans.run(s,9,emit);
        release_build.set_value();
        total+=40;
        using Stage=cudaStreamCaptureStatus;
        constexpr Stage run=cudaStreamCaptureStatusNone;
        constexpr Stage record=cudaStreamCaptureStatusActive;
        assert((stages==std::vector<Stage>{run,run,record,run,run,run}));
        assert(compilations.load()==1);
    }
    {
        Graphs<1,true> plans;
        int recorded=0;
        auto submit=[&](int k){
            total+=k;
            plans.run(s,k,[&]{
                cudaStreamCaptureStatus status;
                check(cudaStreamIsCapturing(s,&status));
                recorded+=status==cudaStreamCaptureStatusActive;
                add<<<1,1,0,s>>>(value,k);
            });
        };
        for(int k:{1,2,3,4,5,6,1,2}) submit(k);
        assert(recorded==0);
        submit(1);
        assert(recorded==1);
    }
    {
        Graphs<1,true> plans;
        auto submit=[&](int k){
            total+=k;
            plans.run(s,k,[&]{add<<<1,1,0,s>>>(value,k);});
            check(cudaStreamSynchronize(s));
        };
        for(int i=0;i<10000 && !plans.replays;i++) submit(1);
        assert(plans.replays==1);
        int before=foreground.load(),evicted=retired.load();
        submit(2);
        submit(2);
#ifdef PERENCE_HOPPER
        for(int i=0;i<10000 && plans.replays==1;i++) submit(2);
        assert(foreground.load()==before && retired.load()==evicted);
#else
        assert(foreground.load()==before+1 && retired.load()==evicted+1);
        submit(2);
#endif
        assert(plans.replays==2);
    }
    {
        Graphs<1> plans;
        auto emit=[&]{add<<<1,1,0,s>>>(value,3);};
        plans.run(s,1,emit);
        fail_next=true;
        try {
            plans.run(s,1,emit);
            return 2;
        } catch(const std::runtime_error&) {}
        plans.run(s,1,emit);
        plans.run(s,1,emit);
        total+=9;
    }
    int got;
    check(cudaMemcpyAsync(&got,value,sizeof(int),cudaMemcpyDeviceToHost,s));
    check(cudaStreamSynchronize(s));
    assert(got==total);
    check(cudaFree(value));
    check(cudaStreamDestroy(s));
    puts("PASS bounded compilation, launch before capture, reuse, eviction and failed capture recovery");
}
