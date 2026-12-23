#include "../kernels/machine.cuh"
#include "../kernels/graphs.cuh"
#include <chrono>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <unistd.h>
#include <cassert>
#include <cstdio>

static_assert(Device::staging_bytes<=32u<<20);

void boundary_tests() {
    auto *file=tmpfile();
    assert(file);
    auto fd=fileno(file);
    constexpr size_t offset=243,bytes=2*Device::staging_bytes+17;
    std::vector<uint8_t> data(offset+bytes),copy(bytes);
    uint32_t state=1;
    for(auto &b:data) {
        state=state*1664525+1013904223;
        b=uint8_t(state>>24);
    }
    assert(fwrite(data.data(),1,data.size(),file)==data.size());
    assert(fflush(file)==0);
    int calls=0;
    Device::read_exact(fd,offset,copy.data(),27,[&](int f,uint8_t *dst,size_t len,size_t pos)->ssize_t {
        if(++calls==1) {
            errno=EINTR;
            return -1;
        }
        return pread(f,dst,std::min(len,size_t(5)),pos);
    });
    assert(calls==7 && !memcmp(data.data()+offset,copy.data(),27));
    Device d;
    int uploads=0;
    d.upload(fd,offset,bytes,[&] {assert(d.weights);++uploads;});
    assert(uploads==1);
    check(cudaMemcpy(copy.data(),d.weights,bytes,cudaMemcpyDeviceToHost));
    assert(!memcmp(data.data()+offset,copy.data(),bytes));
    assert(lseek(fd,0,SEEK_CUR)==off_t(data.size()));
    auto rejects=[&](int input,size_t start,size_t len) {
        try { Device().upload(input,start,len,[]{ assert(false); }); }
        catch(const std::invalid_argument&) { return true; }
        return false;
    };
    assert(rejects(-1,offset,1));
    assert(rejects(fd,offset,0));
    assert(rejects(fd,SIZE_MAX,1));
    try { Device().upload(fd,offset,bytes+1,[]{}); assert(false); }
    catch(const std::runtime_error &e) { assert(!strcmp(e.what(),"truncated weight image")); }
    try {
        Device::read_exact(-1,0,copy.data(),1,pread);
        assert(false);
    } catch(const std::system_error &e) { assert(e.code().value()==EBADF); }
    try {
        Device().upload(fd,offset,bytes,[]{ throw std::runtime_error("setup failed"); });
        assert(false);
    } catch(const std::runtime_error &e) { assert(!strcmp(e.what(),"setup failed")); }
    Device prepared;
    auto owner=std::this_thread::get_id();
    float *output=nullptr;
    auto setup=[&] {
        assert(owner==std::this_thread::get_id());
        assert(prepared.handle && prepared.stream && prepared.bf_input && prepared.weights && !output);
        output=prepared.alloc<float>(prepared.chunk*8192);
        check(cudaMemsetAsync(output,0x5a,prepared.chunk*8192*4,prepared.stream));
        check(cudaMemsetAsync(prepared.bf_input,0x6b,prepared.chunk*8192*2,prepared.stream));
        Layer l{};
        auto base=reinterpret_cast<const BF*>(prepared.weights);
        l.attn.inject=base;
        l.attn.down=base+5*8192;
        l.attn.up=l.attn.down+256*8192;
        l.ab=l.attn.up+256*8192;
        bool invoked=false;
        Graphs<2,true>::prime(prepared.stream,[&]{
            cudaStreamCaptureStatus status;
            check(cudaStreamIsCapturing(prepared.stream,&status));
            assert(status==cudaStreamCaptureStatusActive);
            hc80::compress(prepared,l.attn.down,l.attn.inject,l.attn.up,output,output+264*64,64);
            prepared.gemm_bf(prepared.bf_input,l.ab,output,64,64,2048);
            invoked=true;
        });
        assert(invoked);
        try {
            Graphs<2,true>::prime(prepared.stream,[]{throw std::invalid_argument("prime failed");});
            assert(false);
        } catch(const std::invalid_argument&) {}
    };
    prepared.init(fd,offset,bytes,nullptr,0,4,16,128,setup);
    assert(output);
    cudaStreamCaptureStatus status;
    check(cudaStreamIsCapturing(prepared.stream,&status));
    assert(status==cudaStreamCaptureStatusNone);
    check(cudaStreamSynchronize(prepared.stream));
    std::vector<uint32_t> untouched(prepared.chunk*8192);
    check(cudaMemcpy(untouched.data(),output,untouched.size()*4,cudaMemcpyDeviceToHost));
    for(auto n:untouched) assert(n==0x5a5a5a5au);
    untouched.resize(prepared.chunk*4096);
    check(cudaMemcpy(untouched.data(),prepared.bf_input,untouched.size()*4,cudaMemcpyDeviceToHost));
    for(auto n:untouched) assert(n==0x6b6b6b6bu);
    check(cudaMemcpy(copy.data(),prepared.weights,bytes,cudaMemcpyDeviceToHost));
    assert(!memcmp(data.data()+offset,copy.data(),bytes));
    fclose(file);
}

int main(int argc,char **argv) {
    if(argc==1) { boundary_tests(); return 0; }
    if(argc<3 || argc>4) return 2;
    size_t bytes=std::stoull(argv[2]),offset=argc==4?std::stoull(argv[3]):0;
    int fd=open(argv[1],O_RDONLY);
    assert(fd>=0);
    struct stat st{};
    assert(fstat(fd,&st)==0 && st.st_size>=0);
    assert(bytes>0 && offset<=size_t(st.st_size) && bytes<=size_t(st.st_size)-offset);
    auto host=static_cast<const uint8_t*>(mmap(nullptr,bytes,PROT_READ,MAP_PRIVATE,fd,offset));
    assert(host!=MAP_FAILED);
    Device dev;
    rusage before{},after{};
    getrusage(RUSAGE_SELF,&before);
    auto at=std::chrono::steady_clock::now();
    dev.init(fd,offset,bytes,nullptr,0,76,4096,2048,[]{});
    double seconds=std::chrono::duration<double>(std::chrono::steady_clock::now()-at).count();
    getrusage(RUSAGE_SELF,&after);
    auto cpu=[](rusage r){
        return r.ru_utime.tv_sec+r.ru_stime.tv_sec+(r.ru_utime.tv_usec+r.ru_stime.tv_usec)*1.e-6;
    };
    auto verify=[&](size_t start) {
        uint8_t copy[4096];
        size_t n=std::min(sizeof(copy),bytes-start);
        check(cudaMemcpy(copy,dev.weights+start,n,cudaMemcpyDeviceToHost));
        assert(!std::memcmp(host+start,copy,n));
    };
    for(size_t i=0;i<bytes;i+=17u<<20) verify(i);
    for(size_t i=Device::upload_step;i<bytes;i+=Device::upload_step) verify(i-2048);
    verify(bytes-std::min(bytes,size_t(4096)));
    printf("{\"bytes\":%zu,\"seconds\":%.6f,\"GBps\":%.3f,\"cpu_s\":%.3f,\"minor_faults\":%ld,\"major_faults\":%ld,\"staging_bytes\":%zu,\"peak_rss_kib\":%ld}\n",
           bytes,seconds,bytes/1e9/seconds,cpu(after)-cpu(before),after.ru_minflt-before.ru_minflt,after.ru_majflt-before.ru_majflt,Device::staging_bytes,after.ru_maxrss);
    munmap(const_cast<uint8_t*>(host),bytes);
    close(fd);
}
