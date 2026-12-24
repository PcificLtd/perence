#include "check.cuh"
#define PERENCE_HOPPER
#include "../kernels/linear.cuh"
#include "../kernels/experts.cuh"
#include "../kernels/history.cuh"
#include "../../perence-a100/kernels/pages.cuh"

int main() {
    check_cuda(cudaSetDevice(0));
    for(bool fp8:{true,false}) {
        PageMemory headroom;
        auto tail=static_cast<int8_t*>(headroom.init(4160,fp8));
        int ids[]={4095,4096,4159},offsets[3]={};
        headroom.acquire(ids,offsets,3);
        if(headroom.mapped()>=(1ull<<30))return 7;
        for(int i=0;i<3;i++) {
            size_t pos=size_t(offsets[i]+9*64)*256;
            check_cuda(cudaMemset(tail+pos*(fp8?1024:2048),i+1,256*(fp8?1024:2048)));
            if(fp8)check_cuda(cudaMemset(headroom.scales()+pos*4,1,256*4*sizeof(float)));
        }
        check_cuda(cudaDeviceSynchronize());
        headroom.release(ids,3);
        bool refused=false;
        int invalid=4160;
        try {headroom.acquire(&invalid,nullptr,1);}
        catch(const std::runtime_error &) {refused=true;}
        if(!refused) return 8;
    }
    for(bool fp8:{true,false}) {
        PageMemory pages;
        auto data=static_cast<BF*>(pages.init(129,fp8));
        auto scales=pages.scales();
        if(bool(scales)!=fp8) return 1;
        size_t expected=3ull*64*256*10*1024*(fp8?1:2);
        if(pages.reserved()!=expected+(fp8?(16u<<20):0u) || pages.mapped()!=0) return 2;
        int ids[]={1,63,64,128},offsets[4]={};
        pages.acquire(ids,offsets,4);
        if(pages.mapped()!=pages.reserved()) return 3;
        for(int i=0;i<4;i++) {
            int offset=offsets[i];
            if(offset!=vmm80::base_page(ids[i])) return 4;
            for(int j=0;j<10;j++) {
                size_t token=(offset+64*j)*256;
                check_cuda(cudaMemset(data+token*(fp8?512:1024),0x30+i,256*1024*(fp8?1:2)));
                if(fp8) check_cuda(cudaMemset(scales+token*4,0x40+i,256*16));
            }
        }
        check_cuda(cudaDeviceSynchronize());
        pages.release(ids,4);
        if(pages.mapped()!=expected/3+(fp8?(16u<<20):0u)) return 5;
        printf("fp8=%d reserved=%zu retained=%zu peak=%zu\n",fp8,pages.reserved(),pages.mapped(),pages.high_water());
    }
}
