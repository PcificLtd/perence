#include "check.cuh"
#define PERENCE_HOPPER
#include "../kernels/linear.cuh"
#include "../kernels/experts.cuh"
#include "../../perence-a100/kernels/routing.cuh"

int main() {
    constexpr int rows=33;
    Buffer<float> logits(rows*256),x(rows*2048),scores(rows*10),reference(rows*10);
    Buffer<BF> w(2048);
    Buffer<int8_t> expected(x.n),packed(x.n),memory(hopper::experts::bytes(rows));
    Buffer<int> ids(rows*8);
    for(size_t i=0;i<w.n;i++)w[i]=BF(sample(37+i));
    for(size_t i=0;i<x.n;i++)x[i]=sample(89101+i);
    for(int m:{1,2,3,4,5,6,7,8,9,12,16,24,32,33}) {
        for(int kind=0;kind<3;kind++) {
            for(size_t i=0;i<logits.n;i++)
                logits[i]=kind==1?(i%2?0.f:-0.f):kind==2 && i%256<5?4.f:sample(i+239);
            router<<<a100_route_grid(m),256>>>(logits.p,ids.p,reference.p,x.p,w.p,
                                             reference.p+m*8,expected.p,reference.p+m*9);
            auto ws=hopper::experts::layout(memory.p,m);
            bool planned=hopper::route_plan(nullptr,logits.p,scores.p,x.p,w.p,scores.p+m*8,packed.p,scores.p+m*9,ws);
            if(planned!=(m<=8))return 9;
            check_cuda(cudaDeviceSynchronize());
            if(!planned)continue;
            for(int i=0;i<m*10;i++)near(scores[i],reference[i],0,"route",m,i);
            for(int i=0;i<m*2048;i++)if(expected[i]!=packed[i])return 3;
            std::array<int,rows*8> used{};
            int n=ws.tiles[0].x,offset=0,last=-1;
            if(n<1 || n>m*8)return 4;
            for(int i=1;i<=n;i++) {
                auto v=ws.tiles[i];
                if(v.x<last || v.x>=256 || v.z<1 || v.z>8 || v.y!=offset)return 5;
                last=v.x;
                for(int j=0;j<v.z;j++) {
                    if(offset>=m*8)return 6;
                    int rank=ws.sorted[offset++];
                    if(rank<0 || rank>=m*8 || used[rank]++ || ids[rank]!=v.x)return 7;
                }
            }
            if(offset!=m*8)return 8;
        }
        if(m<=8)printf("exact route selection, shared gate, FP8 scales and packed indices at %d rows\n",m);
    }
}
