#pragma once

extern "C" size_t q4_native_session_bytes(const Engine *e,size_t len) {
    return (30*(state_words+conv_words)+ple_words+2048)*sizeof(float)
           +(e->drafting?A100Draft::slot_values*sizeof(BF):0)
           +10*len*((e->arena.scales()?1040:2048)+32*sizeof(BF));
}

extern "C" int q4_native_session(Engine *e,int slot,int len,const int *pages,unsigned char *data,
                                 size_t size,int restore) {
    return guard([&]{
        if(slot<0 || slot>=e->slots || !e->states.active(slot) || !pages || !data ||
           len<64 || len>e->capacity || len%64 || size!=q4_native_session_bytes(e,len))
            throw std::runtime_error("invalid session geometry");
        check(cudaStreamSynchronize(e->stream));
        size_t offset=0;
        auto copy=[&](void *device,size_t pitch,unsigned char *host,size_t step,size_t bytes,int height) {
            if(restore) check(cudaMemcpy2D(device,pitch,host,step,bytes,height,cudaMemcpyHostToDevice));
            else check(cudaMemcpy2D(host,step,device,pitch,bytes,height,cudaMemcpyDeviceToHost));
        };
        auto block=[&](void *device,size_t bytes,int height=1,int stride=1) {
            copy(device,bytes*stride,data+offset,bytes,bytes,height);
            offset+=bytes*height;
        };
        block(e->ssm+size_t(slot)*30*state_words,30*state_words*sizeof(float));
        block(e->conv+size_t(slot)*conv_words,conv_words*sizeof(float),30,e->slots);
        block(e->history+size_t(slot)*ple_words,ple_words*sizeof(float));
        block(e->hidden+size_t(slot)*2048,2048*sizeof(float));
        if(e->drafting) block(e->draft.ring+slot*A100Draft::slot_values,A100Draft::slot_values*sizeof(BF));
        auto matrix=[&](void *base,size_t width) {
            int count=(len+255)/256;
            for(int i=0;i<count;) {
                int page=vmm80::base_page(pages[i]),j=i+1;
                while(j<count && vmm80::base_page(pages[j])==page+j-i) ++j;
                auto device=static_cast<unsigned char*>(base)+size_t(page)*256*width;
                size_t bytes=(std::min(len,256*j)-256*i)*width;
                copy(device,e->layer_span*256*width,data+offset+256*i*width,len*width,bytes,10);
                i=j;
            }
            offset+=size_t(len)*10*width;
        };
        if(e->arena.scales()) {
            matrix(e->kv,1024);
            matrix(e->arena.scales(),4*sizeof(float));
        } else matrix(e->kv,1024*sizeof(BF));
        matrix(e->keys,32*sizeof(BF));
        if(restore) check(cudaStreamSynchronize(nullptr));
        if(offset!=size) throw std::runtime_error("session size mismatch");
    });
}
