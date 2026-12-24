#include "check.cuh"
#include "../kernels/history.cuh"
#include "../../perence-a100/kernels/attention.cuh"
#include <cstring>

template<class T>
void equal(const Buffer<T> &a,const Buffer<T> &b) {
    if(a.n!=b.n || std::memcmp(a.p,b.p,a.n*sizeof(T)))std::exit(3);
}

struct Storage {
    Buffer<int8_t> memory;
    Buffer<BF> raw,keys;
    Buffer<float> scales,query;
    Storage(int n,int m):memory(n*2048),raw(n*raw_width),keys(n*32),scales(n*4),query(m*4096) {
        check_cuda(cudaMemset(memory.p,0,memory.n));
        check_cuda(cudaMemset(raw.p,0,raw.n*2));
        check_cuda(cudaMemset(keys.p,0,keys.n*2));
        check_cuda(cudaMemset(scales.p,0,scales.n*4));
    }
};

int main() {
    for(int len:{1,2,3,4,5,6,7,8}) {
        constexpr int streams=8,n=streams*512;
        int m=streams*len;
        Storage separate(n,m),together(n,m);
        Buffer<Row> rows(m);
        Buffer<int> map(streams*4096);
        Buffer<float> buf(m*9216),ix(m*128);
        Buffer<BF> w(768);
        for(int i=0;i<streams;i++) {
            map[i*4096]=i*2+1;
            map[i*4096+1]=i*2;
            for(int j=0;j<len;j++) {
                int p=252+i+j;
                rows[i*len+j]={i,p,p-1,1,0,0,-1,0x0002fffd};
            }
        }
        for(size_t i=0;i<buf.n;i++)buf[i]=sample(i+1234);
        for(size_t i=0;i<ix.n;i++)ix[i]=sample(i+271);
        for(size_t i=0;i<w.n;i++)w[i]=BF(sample(i+5483));
        auto run=[&](auto a,auto b) {
            qkv_store<<<dim3(18,m),128>>>(rows.p,map.p,buf.p,w.p,w.p+256,separate.query.p,a);
            index_store<<<dim3(1,m),128>>>(rows.p,map.p,ix.p,w.p,w.p+512,separate.raw.p,separate.keys.p,len,128);
            save_heads<<<dim3(19,m),128>>>(rows.p,map.p,buf.p,w.p,w.p+256,together.query.p,b,
                                         ix.p,w.p+512,together.raw.p,together.keys.p,len);
            check_cuda(cudaDeviceSynchronize());
            equal(separate.memory,together.memory);
            equal(separate.raw,together.raw);
            equal(separate.keys,together.keys);
            equal(separate.scales,together.scales);
            equal(separate.query,together.query);
        };
        run(hopper::History{separate.memory.p,separate.scales.p},hopper::History{together.memory.p,together.scales.p});
        run(reinterpret_cast<BF*>(separate.memory.p),reinterpret_cast<BF*>(together.memory.p));
        printf("exact FP8 and BF16 keys and history across 8 slots, length=%d\n",len);
    }
}
