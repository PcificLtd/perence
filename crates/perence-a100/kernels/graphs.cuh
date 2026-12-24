#pragma once

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <future>
#include <memory>
#include <type_traits>
#include <unordered_map>
#include <utility>

template<int Limit,bool Background=false>
class Graphs {
    static_assert(Limit>0);
#ifdef PERENCE_HOPPER
    static constexpr bool retire_async=Background;
#else
    static constexpr bool retire_async=false;
#endif
    struct Release {
        void operator()(cudaGraphExec_t exec) const {cudaGraphExecDestroy(exec);}
        void operator()(cudaGraph_t graph) const {cudaGraphDestroy(graph);}
    };
    using Exec=std::unique_ptr<std::remove_pointer_t<cudaGraphExec_t>,Release>;
    using Capture=std::unique_ptr<std::remove_pointer_t<cudaGraph_t>,Release>;

    struct Plan {
        Exec exec;
        uint64_t last;
    };
    struct Visit {
        uint64_t last;
        bool repeated;
    };
    uint64_t tick{},building{};
    std::unordered_map<uint64_t,Visit> seen;
    std::unordered_map<uint64_t,Plan> active;
    std::future<Exec> pending;

    static Exec compile(Capture graph) {
        cudaGraphExec_t exec=nullptr;
        check(cudaGraphInstantiate(&exec,graph.get(),0));
        Exec result(exec);
        check(cudaGraphDestroy(graph.release()));
        return result;
    }

    template<class Map> static auto oldest(Map &plans) {
        return std::min_element(plans.begin(),plans.end(),[](const auto &a,const auto &b){
            return a.second.last<b.second.last;
        });
    }

    template<class F> static Capture record(cudaStream_t stream,F &f) {
        cudaGraph_t graph=nullptr;
        check(cudaStreamBeginCapture(stream,cudaStreamCaptureModeThreadLocal));
        try {f();}
        catch(...) {
            cudaStreamEndCapture(stream,&graph);
            if(graph) cudaGraphDestroy(graph);
            throw;
        }
        auto status=cudaStreamEndCapture(stream,&graph);
        Capture capture(graph);
        check(status);
        return capture;
    }

    auto install(uint64_t id,Exec exec) {
        seen.erase(id);
        return active.emplace(id,Plan{std::move(exec),tick}).first;
    }

public:
    uint64_t replays=0;
    Graphs()=default;
    Graphs(const Graphs&)=delete;
    Graphs& operator=(const Graphs&)=delete;

    template<class F> static void prime(cudaStream_t stream,F f) {
        record(stream,f);
    }

    template<class F> void run(cudaStream_t stream,uint64_t id,F f) {
        ++tick;
        if constexpr(Background) {
            if(pending.valid() && pending.wait_for(std::chrono::seconds(0))==std::future_status::ready)
                install(building,pending.get());
        }
        auto it=active.find(id);
        if(it==active.end()) {
            auto candidate=seen.find(id);
            if(candidate==seen.end()) {
                if(seen.size()==64) seen.erase(oldest(seen));
                seen.emplace(id,Visit{tick,false});
                return f();
            }
            if constexpr(Background) {
                f();
                auto &mark=candidate->second;
                if(pending.valid() || (!mark.repeated && mark.last+1!=tick)) {
                    mark={tick,true};
                    return;
                }
            }
            auto capture=record(stream,f);
            bool full=active.size()==Limit;
            Exec retired;
            if(full) {
                auto victim=oldest(active);
                if constexpr(retire_async) retired=std::move(victim->second.exec);
                active.erase(victim);
            }
            if constexpr(Background) {
                if(!full || retire_async) {
                    building=id;
                    pending=std::async(std::launch::async,[](Exec old,Capture graph){
                        old.reset();
                        return compile(std::move(graph));
                    },std::move(retired),std::move(capture));
                    return;
                }
            }
            it=install(id,compile(std::move(capture)));
            if constexpr(Background) return;
        }
        it->second.last=tick;
        check(cudaGraphLaunch(it->second.exec.get(),stream));
        ++replays;
    }
};
