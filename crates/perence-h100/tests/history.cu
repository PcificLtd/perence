#include "check.cuh"
#include "../kernels/history.cuh"
#include "../../perence-a100/kernels/attention.cuh"

int main() {
    for(const void *kernel:{reinterpret_cast<const void*>(sparse80::grouped<true,1,BF*>),
                            reinterpret_cast<const void*>(sparse80::grouped<true,1,hopper::History>),
                            reinterpret_cast<const void*>(sparse80::grouped<true,4,hopper::History>),
                            reinterpret_cast<const void*>(sparse80::grouped<false,1,hopper::History>),
                            reinterpret_cast<const void*>(sparse80::grouped<false,4,hopper::History>)}) {
        cudaFuncAttributes attr{};
        check_cuda(cudaFuncGetAttributes(&attr,kernel));
        printf("registers=%d local=%zu\n",attr.numRegs,attr.localSizeBytes);
        if(attr.localSizeBytes) return 2;
    }
    constexpr int pages=17,n=pages*256,rows=4099;
    Buffer<int> map(4096),top(rows*512);
    Buffer<Row> r(rows);
    Buffer<float> buf(rows*9216),q(rows*4096),other(rows*4096),scale(n*4),
        expected(rows*4096),actual(rows*4096),scratch(4*1024*1024);
    Buffer<int8_t> data(n*1024);
    Buffer<BF> norms(256),high(n*1024),reference(n*1024);
    for(int i=0;i<pages;i++) map[i]=(i*3+7)%pages;
    for(int i=0;i<rows;i++) {
        r[i]={0,i,i,0,0,0,0,0};
        for(int j=0;j<512;j++) {
            int span=std::max(1,(i+1)/2048);
            top[i*512+j]=j*span+mix_bits(i*1339+j)%span;
        }
    }
    for(int i=0;i<256;i++) norms[i]=BF(0.5f*sample(i));
    for(size_t i=0;i<buf.n;i++) buf[i]=sample(i+37);
    for(int c=0;c<512;c++) buf[8704+c]=0;
    hopper::History history{data.p,scale.p};
    qkv_store<<<dim3(18,rows),128>>>(r.p,map.p,buf.p,norms.p,norms.p,q.p,high.p);
    qkv_store<<<dim3(18,rows),128>>>(r.p,map.p,buf.p,norms.p,norms.p,other.p,history);
    check_cuda(cudaDeviceSynchronize());
    double error=0,signal=0;
    for(int i=0;i<rows;i++) {
        int id=map[i/256]*256+i%256;
        for(int j=0;j<4096;j++) near(other[i*4096+j],q[i*4096+j],0,"query",i,j);
        for(int h=0;h<4;h++) {
            int offset=id*1024+h*256;
            float s=scale[id*4+h],peak=0;
            for(int j=0;j<256;j++) {
                float want=high[offset+j],got=decoded(data[offset+j])*s;
                if(h>=2) want=buf[i*9216+8192+h*256+j];
                reference[offset+j]=BF(got);
                peak=std::max(peak,std::abs(want));
                signal+=double(want)*want;
                error+=double(got-want)*(got-want);
                if(h>=2) near(data[offset+j],e4(want*(1.f/s)),0,"value bytes",i,j);
            }
            near(s,peak>0?peak/448.f:1.f,h<2?s*0.004:0,"scale",i,h);
        }
    }
    printf("history normalized error=%.9g\n",std::sqrt(error/signal));
    if(!(error<0.001*signal)) return 1;
    for(const auto &span:std::vector<std::pair<int,int>>{{0,1},{250,15},{0,96},{0,97},{0,101},{0,511},{0,1024},{0,2048},{1826,257},{2079,4},{2157,33},{2072,96},{2950,232},{0,4099},{2301,1023},{3750,349},{4095,4}}) {
        int start=span.first,count=span.second;
        auto run=[&](auto cache,float *out) {
            int stride=(start+count+3)/4;
            if(stride<=512 && count<=1024)
                sparse80::short_attention(nullptr,r.p+start,map.p,buf.p+start*9216,q.p+start*4096,cache,
                                           top.p+start*512,out,count,scratch.p);
            else launch_attention(nullptr,r.p+start,map.p,buf.p+start*9216,q.p+start*4096,cache,
                                  top.p+start*512,out,count,count,stride,scratch.p);
        };
        run(reference.p,expected.p);
        run(history,actual.p);
        check_cuda(cudaDeviceSynchronize());
        for(int i=0;i<count*4096;i++) near(actual[i],expected[i],0,"attention",i/4096,i%4096);
        printf("history start=%d count=%d exact\n",start,count);
    }
}
