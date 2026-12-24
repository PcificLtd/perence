#include "machine.cuh"
#include "graphs.cuh"
#include "pages.cuh"
#include "routing.cuh"
#include "verify.cuh"
#include "vision.cuh"
#include "sampling.cuh"
#include "delta.cuh"

constexpr int vocab=248320;
__global__ void max_word(const float *scores,const int *ids,int n,float *values,int *tokens) {
    int t=threadIdx.x,b=blockIdx.y;
    float m=-CUDART_INF_F;
    int id=vocab;
    for(int i=t+256*blockIdx.x;i<n;i+=256*gridDim.x) {
        float x=scores[b*n+i];
        int j=ids?ids[b*n+i]:i;
        if(!isfinite(x)) {x=CUDART_INF_F;j=-1;}
        if(x>m || (x==m && j<id)) {m=x; id=j;}
    }
    winner(m,id);
    __shared__ float partial[8];
    __shared__ int index[8];
    if(t%32==0) {partial[t/32]=m; index[t/32]=id;}
    __syncthreads();
    if(t<32) {
        m=t<8?partial[t]:-CUDART_INF_F;
        id=t<8?index[t]:vocab;
        winner(m,id);
        if(t==0) {
            if(values) values[b*gridDim.x+blockIdx.x]=m;
            tokens[b*gridDim.x+blockIdx.x]=id;
        }
    }
}

__global__ void state_copy(float *states,float *conv,float *ple,int src,int dst,int slots) {
    int i=(blockIdx.x*256+threadIdx.x)*4,layer=blockIdx.y;
    float *p;
    int width;
    if(i<state_words) {p=states+layer*state_words; width=30*state_words;}
    else if(i<state_words+conv_words) {p=conv+size_t(layer)*slots*conv_words; width=conv_words; i-=state_words;}
    else if(layer==0) {p=ple; width=ple_words; i-=state_words+conv_words;}
    else return;
    p+=i;
    float4 v=src<0?float4{}:load4(p+src*width);
    *reinterpret_cast<float4*>(p+dst*width)=v;
}

template<int Width>
__device__ __forceinline__ void fill_page(BF *base,int src,int dst,int offset,int span) {
    if(offset<256*Width){
        auto p=reinterpret_cast<uint4*>(base+size_t(blockIdx.y)*span*256*Width+offset);
        p[size_t(vmm80::base_page(dst))*256*Width/8]=src<0?uint4{}:p[size_t(vmm80::base_page(src))*256*Width/8];
    }
}

__global__ void page_copy(BF *cache,BF *raw,BF *compressed,int src,int dst,const int *ids,int span,float *scales) {
    int j=(blockIdx.x*256+threadIdx.x)*8;
    if(ids) dst=ids[blockIdx.z];
    if(scales) {
        fill_page<512>(cache,src,dst,j,span);
        fill_page<8>(reinterpret_cast<BF*>(scales),src,dst,j,span);
    } else fill_page<1024>(cache,src,dst,j,span);
    fill_page<raw_width>(raw,src,dst,j,span);
    fill_page<32>(compressed,src,dst,j,span);
}

__global__ void gather_last(float *state,float *outputs,float *inject,int first,int last) {
    int i=(blockIdx.x*256+threadIdx.x)*4;
    *reinterpret_cast<float4*>(state+first*8192+i)=load4(state+last*8192+i);
    if(i<2048) *reinterpret_cast<float4*>(outputs+first*2048+i)=load4(outputs+last*2048+i);
    if(!i) *reinterpret_cast<float4*>(inject+first*4)=load4(inject+last*4);
}

struct Group {
    const int2 *spans;
    int count,width;
};

__global__ void gather_ends(const float *state,const float *y,const float *inj,const int2 *spans,
                            float *compact,float *outputs,float *gates,int n) {
    int j=blockIdx.y,i=(blockIdx.x*256+threadIdx.x)*4,src=j;
    if(j>=n) {
        int2 part=spans[j-n];
        src=n+part.x+part.y-1;
    }
    *reinterpret_cast<float4*>(compact+j*8192+i)=load4(state+src*8192+i);
    if(i<2048) *reinterpret_cast<float4*>(outputs+j*2048+i)=load4(y+src*2048+i);
    if(!i) *reinterpret_cast<float4*>(gates+j*4)=load4(inj+src*4);
}

__global__ void save_ends(const Row *rows,const int2 *spans,const float *x,float *hidden) {
    int j=blockIdx.y,i=(blockIdx.x*256+threadIdx.x)*4;
    int slot=rows[spans[j].x].slot;
    *reinterpret_cast<float4*>(hidden+slot*2048+i)=load4(x+j*2048+i);
}

using Poll=bool(*)(const void*,int);

struct Prefill {
    Poll closed;
    const void *context;
    int interval;
    cudaEvent_t ready{};

    Prefill(Poll poll,const void *job,int rows):closed(poll),context(job),
        interval(rows>=4096?1:rows>=2048?2:rows>=1024?4:8) {
        check(cudaEventCreateWithFlags(&ready,cudaEventDisableTiming));
    }
    ~Prefill(){cudaEventDestroy(ready);}

    bool stop(cudaStream_t stream,int layer) {
        if(layer%interval) return false;
        if(layer) check(cudaEventSynchronize(ready));
        if(closed(context,layer)) {
            check(cudaStreamSynchronize(stream));
            return true;
        }
        if(layer) check(cudaEventRecord(ready,stream));
        return false;
    }
};

struct Engine:Device {
    PageMemory arena;
    IndexMemory index;
    StateMemory states;
    DraftMemory rings;
    ScratchMemory scratch;
    WorkMemory<vocab,A100Vision::words_per_patch> work;
    size_t peak_mapped{},initial_mapped{};
    Layer layers[40];
    HC final_mix;
    Matrix head;
    const BF *embedding,*key,*value,*qnorm,*knorm,*vnorm,*ple_kernel;
    Row *rows;
    int2 *spans;
    BF *ngrams,*kv,*raw_keys,*keys;
    float *x,*res,*buf,*aux,*mid,*gated,*low,*inj,*y,*ab,*ix,*scores,*routing,*ssm,*conv,*history;
    float *logits,*partial,*hidden;
    int *pages,*freed,*ids,*top,*choice,*tokens;
    void *workspace;
    A100Vision vision;
    A100Draft draft;
    Row *committed;
    BF *taps;
    verification::History<30> transitions;
    float *images,*convolutions,*lexical,*temps,*uniforms;
    int *accepted,*positions;
    Filter *filters;
    unsigned *masks;
    Ranked *ranked;
    draft80::Key *parts;
    int limit,layer_span;
    bool drafting;
    bool graphs;
    Graphs<32,true> target_plans;
    Graphs<24> draft_plans;

    size_t temp_bytes(size_t rows) const {
        return rows*(46548+(drafting?5120:0))*sizeof(float);
    }

    void arrange(int count) {
        int m=std::min(chunk,((count+255)/256)*256);
        auto *base=static_cast<float*>(scratch.grow(temp_bytes(m)));
        auto *ptr=base;
        auto take=[&](int width) {
            float *out=ptr;
            ptr+=size_t(m)*width;
            return out;
        };
        x=take(2048);
        res=take(8192);
        buf=take(12288);
        aux=take(8192);
        mid=take(8192);
        gated=take(4096);
        low=take(256);
        inj=take(4);
        y=take(2048);
        ab=take(64);
        ix=take(640);
        routing=take(8);
        ids=reinterpret_cast<int*>(take(8));
        top=reinterpret_cast<int*>(take(512));
        if(drafting) taps=reinterpret_cast<BF*>(take(5120));
        if(size_t(ptr-base)*sizeof(float)!=temp_bytes(m))
            throw std::runtime_error("invalid temporary layout");
        record_usage();
    }

    void record_usage() {
        peak_mapped=std::max(peak_mapped,arena.mapped()+index.mapped()+states.mapped()+rings.mapped()+scratch.mapped()+work.mapped()+transitions.mapped());
    }

    void release(int slot) {
        states.release(slot);
        if(drafting) rings.release(slot);
    }

    void setup(bool use_graphs,bool use_draft,bool fp8) {
        for(int i=0;i<40;i++) layers[i]=layer(i);
        std::string prefix="model.language_model.";
        embedding=bf(prefix+"embed_tokens.weight",size_t(vocab)*2048);
        final_mix=hyper(prefix+"hyper_connection_mixer.",false);
        head=matrix("lm_head.weight",vocab,2048);
        prefix+="layers.1.ple.";
        key=bf(prefix+"key_proj.weight",8192*2048);
        value=bf(prefix+"value_proj.weight",2048*2048);
        qnorm=bf(prefix+"norm_query.weight",8192);
        knorm=bf(prefix+"norm_key.weight",8192);
        vnorm=bf(prefix+"norm_conv.weight",8192);
        ple_kernel=bf(prefix+"conv1d.weight",8192*4);
        limit=std::min(chunk,std::max(64,slots*8));
        graphs=use_graphs;
        drafting=use_draft;
        work.init(capacity,chunk,limit,drafting?std::min({slots,64,chunk/8})*8:0);
        images=work.images;
        logits=work.logits;
        vision.init(*this,logits);
        scores=logits;
        workspace=logits;
        parts=alloc<draft80::Key>(limit*draft80::partitions*32);
        if(drafting){
            static_assert(A100Draft::slot_values*sizeof(BF)==(10ull<<20));
            auto *ring=static_cast<BF*>(rings.init(slots));
            draft.init(*this,embedding,head.w,head.scale,ring,logits,parts,limit);
            int count=std::min(slots,64)*8;
            committed=alloc<Row>(count);
            transitions.init(*this,draft.max_batch);
            convolutions=work.convolutions;
            lexical=alloc<float>(count*8192);
            temps=alloc<float>(slots);
            uniforms=alloc<float>(count);
            accepted=alloc<int>(slots);
            positions=alloc<int>(count);
        }
        rows=alloc<Row>(chunk);
        spans=alloc<int2>(slots);
        ngrams=alloc<BF>(chunk*2048);
        pages=alloc<int>(slots*4096);
        freed=alloc<int>(4096);
        kv=static_cast<BF*>(arena.init(capacity/256,fp8));
        layer_span=std::min(capacity/256,64);
        raw_keys=work.raw;
        keys=static_cast<BF*>(index.init(capacity/256));
        ssm=states.init(slots);
        conv=alloc<float>(size_t(slots)*30*conv_words);
        history=alloc<float>(size_t(slots)*ple_words);
        scratch.init(temp_bytes(chunk));
        arrange(1);
        hidden=alloc<float>(slots*2048);
        filters=alloc<Filter>(limit);
        masks=alloc<unsigned>(limit*(vocab/32));
        ranked=alloc<Ranked>(limit);
        partial=alloc<float>(limit*128);
        choice=alloc<int>(limit*128);
        tokens=alloc<int>(limit);
        int first=0;
        map(0,&first,nullptr,1);
        arena.release(&first,1);
        index.release(&first,1);
        release(0);
        initial_mapped=peak_mapped;
        total_bytes+=initial_mapped;
        check(cudaMemsetAsync(hidden,0,slots*2048*4,stream));
        check(cudaMemsetAsync(conv,0,size_t(slots)*30*conv_words*4,stream));
        check(cudaMemsetAsync(history,0,size_t(slots)*ple_words*4,stream));
        check(cudaStreamSynchronize(stream));
    }

    void map(int slot,const int *ids,int *mapped,int count) {
        work.pages(ids,count);
        arena.acquire(ids,mapped,count);
        index.acquire(ids,nullptr,count);
        acquire(slot);
    }

    void acquire(int slot) {
        constexpr size_t size=30*state_words;
        if(states.acquire(slot)) check(cudaMemsetAsync(ssm+slot*size,0,size*sizeof(float),stream));
        if(drafting && rings.acquire(slot)) {
            constexpr auto words=A100Draft::slot_values;
            check(cudaMemsetAsync(draft.ring+slot*words,0,words*sizeof(BF),stream));
        }
        record_usage();
    }

    void mix(const HC &h,int m,const float *previous,int start=0,bool packed=false,
             q4::experts::Reduction pending={}) {
        float *r=packed?mid:res+start*8192,*g=packed?ab:inj+start*4;
        if(a100_mix(stream,r,h.norm,h.down,h.up,h.inject,aux,low,buf,g,x,m,bf_input,previous,pending)) return;
        a100_mix_prompt(*this,r,h.norm,h.down,h.up,h.inject,aux,low,buf,g,x,m,previous,pending);
    }

    void ple(int batch,int len,int tail,bool verify,Group pack) {
        int n=batch*len,m=n+tail;
        if(!a100_bf_packed(stream,ngrams,key,buf,m,8192,2048)) gemm_bf(ngrams,key,buf,m,8192,2048);
        if(!a100_bf_packed(stream,ngrams,value,y,m,2048,2048)) gemm_bf(ngrams,value,y,m,2048,2048);
        ple_gate<<<dim3(4,m),256,0,stream>>>(res,buf,y,qnorm,knorm,vnorm,aux,mid);
        if(batch) launch_ple(stream,rows,batch,len,aux,mid,ple_kernel,history,res,verify?lexical:nullptr);
        if(tail) launch_ple(stream,rows+n,std::max(1,pack.count),tail,
            aux+n*8192,mid+n*8192,ple_kernel,history,res+n*8192,nullptr,pack.spans,pack.width);
    }

    void gdn(const Layer &l,int j,int batch,int len,int tail,bool verify,Group pack) {
        int n=batch*len,m=n+tail;
        float *memory=ssm+size_t(j)*state_words;
        float *cv=conv+size_t(j)*slots*conv_words;
        if(verify) {
            transitions.trace(stream,rows,batch,len,buf,l.conv,cv,aux,
                convolutions+size_t(j)*n*8192,ab,l.decay,l.dt,memory,mid,j);
        } else if(batch) {
            fast_gdn<30>(stream,rows,batch,len,buf,l.conv,cv,aux,ab,l.decay,l.dt,memory,mid,workspace);
        }
        if(pack.count) {
#ifdef PERENCE_HOPPER
            packed_conv(stream,rows+n,pack.spans,pack.count,pack.width,buf+n*12288,l.conv,cv,aux+n*8192);
#else
            conv_gate<true><<<dim3(32,pack.count),256,0,stream>>>(rows+n,0,buf+n*12288,l.conv,cv,aux+n*8192,nullptr,pack.spans);
#endif
            packed_delta<30>(stream,rows+n,pack.spans,pack.count,pack.width,aux+n*8192,ab+n*64,l.decay,l.dt,
                memory,mid+n*4096,workspace);
        } else if(tail) {
            fast_gdn<30>(stream,rows+n,1,tail,buf+n*12288,l.conv,cv,aux+n*8192,ab+n*64,
                l.decay,l.dt,memory,mid+n*4096,workspace);
        }
#ifdef PERENCE_HOPPER
        hopper::gate_quant<<<m,1024,0,stream>>>(mid,buf,l.norm,xq,xs);
        check(q4::linear_q(stream,xq,xs,l.out.w,l.out.scale,y,m,l.out.n,l.out.k));
#else
        delta_norm<<<dim3(8,m),128,0,stream>>>(mid,buf,l.norm,gated);
        linear(gated,l.out,y,m);
#endif
    }

    void attention(const Layer &l,int j,int m,int len,int tail,int stride,Group pack) {
        size_t first=size_t(j)*layer_span*256;
#ifdef PERENCE_HOPPER
        if(arena.scales()) {
            hopper::History cache{reinterpret_cast<int8_t*>(kv)+first*1024,arena.scales()+first*4};
            return attend(l,j,m,len,tail,stride,pack,cache);
        }
#endif
        attend(l,j,m,len,tail,stride,pack,kv+first*1024);
    }

    template<class Cache>
    void attend(const Layer &l,int j,int m,int len,int tail,int stride,Group pack,Cache cache) {
        BF *raw=raw_keys+size_t(j)*layer_span*256*raw_width;
        BF *blocks=keys+size_t(j)*layer_span*256*32;
#ifdef PERENCE_HOPPER
        if(!tail && len>0 && len<=8 && stride<=512 && m<=512) {
            save_heads<<<dim3(19,m),128,0,stream>>>(rows,pages,buf,l.qn,l.kn,aux,cache,ix,l.ikn,raw,blocks,len);
            return sparse80::short_attention(stream,rows,pages,buf,aux,cache,top,gated,m,scores);
        }
#endif
        qkv_store<<<dim3(18,m),128,0,stream>>>(rows,pages,buf,l.qn,l.kn,aux,cache);
        int width=index_width(m,stride);
        auto run=[&](int i,int count,int length) {
            int span=length?stride:512;
            launch_index(stream,rows+i,pages,ix+i*width,l.iqn,l.ikn,raw,blocks,count,length,span,scores,top+i*512,width);
            if(span<=512 && count<=1024)
                sparse80::short_attention(stream,rows+i,pages,buf+i*9216,aux+i*4096,cache,top+i*512,
                                          gated+i*4096,count,scores);
            else launch_attention(stream,rows+i,pages,buf+i*9216,aux+i*4096,cache,top+i*512,gated+i*4096,count,std::max(length,1),span,scores);
        };
        if(m>tail) run(0,m-tail,len);
        if(tail) run(m-tail,tail,pack.count?0:tail);
    }

    void moe(const Layer &l,int m,q4::experts::Reduction *pending) {
        a100_project(*this,x,l.router,low,m,256);
        q4::Routes dispatch{ids};
#ifdef PERENCE_HOPPER
        dispatch.prepared=hopper::route_plan(stream,low,routing,x,l.shared,ab,xq,xs,hopper::experts::layout(workspace,m));
        if(!dispatch.prepared)
#endif
        router<<<a100_route_grid(m),256,0,stream>>>(low,ids,routing,x,l.shared,ab,xq,xs);
        check(q4::run_experts(stream,xq,xs,dispatch,routing,l.gu.w,l.gu.scale,l.down.w,l.down.scale,
            y,m,workspace,l.shared_gu.w,l.shared_gu.scale,l.shared_down.w,l.shared_down.scale,ab,pending));
    }

    bool forward(int batch,int len,int tail,int stride,int outputs,int mode,Group pack,Prefill *probe=nullptr) {
        int n=batch*len,m=n+tail;
        bool verify=mode&8,feed=mode&4;
        q4::experts::Reduction pending{};
        embeddings<<<dim3(8,m),256,0,stream>>>(rows,embedding,images,res);
        for(int i=0;i<40;i++){
            if(probe && probe->stop(stream,i)) return false;
            const auto &l=layers[i];
            if(i==1) {
                hc_add<<<dim3(8,m),256,0,stream>>>(res,y,inj);
                ple(batch,len,tail,verify,pack);
            }
            mix(l.attn,m,i<2?nullptr:y,0,false,pending);
            bool sparse=i%4==3;
            int width=sparse?index_width(m,stride):64;
            auto side=sparse?l.index+(640-width)*2048:l.ab;
            auto output=sparse?ix:ab;
            bool tap=(verify || feed) && i>=20 && i<=36 && i%4==0;
            if(hc80::combined_projection(m,width)) {
                hc80::project_quant(stream,x,bf_input+256*m,side,output,xq,xs,
                    tap?taps+2048*(i/4-5):nullptr,m,width);
                check(q4::linear_q(stream,xq,xs,l.qkv.w,l.qkv.scale,buf,m,l.qkv.n,2048));
            } else {
                if(tap) save_tap<<<dim3(2,m),256,0,stream>>>(x,taps,i/4-5);
                linear(x,l.qkv,buf,m);
                a100_project(*this,x,side,output,m,width);
            }
            if(sparse) {
                attention(l,i/4,m,len,tail,stride,pack);
                linear(gated,l.out,y,m);
            } else gdn(l,i-i/4,batch,len,tail,verify,pack);
            mix(l.mlp,m,y);
            moe(l,m,i>0 && i<39 ? &pending : nullptr);
        }
        if(feed) {
            for(int i=tail?n:0;i<m;i+=2048) check(draft.ingest(*this,rows+i,taps+size_t(i)*10240,std::min(m-i,2048)));
        }
        if(probe && probe->stop(stream,40)) return false;
        if(!outputs && !(mode&16)) return true;
        if(pack.count && (mode&80)) {
            gather_ends<<<dim3(8,n+pack.count),256,0,stream>>>(res,y,inj,pack.spans,mid,gated,ab,n);
            mix(final_mix,n+pack.count,gated,0,true);
            if(mode&16) save_ends<<<dim3(2,pack.count),256,0,stream>>>(rows+n,pack.spans,x+n*2048,hidden);
        } else if(tail && (mode&80)) {
            if(tail>1) gather_last<<<8,256,0,stream>>>(res,y,inj,n,m-1);
            mix(final_mix,n+1,y);
        } else {
            int count=std::max(outputs,1);
            mix(final_mix,count,y+(n-count)*2048,n-count);
        }
        if(outputs) readout(x,outputs,mode);
        return true;
    }

    void readout(const float *values,int outputs,int mode) {
#ifndef PERENCE_HOPPER
        if((mode&3)==1 && outputs>8) {
            check(q4::quantize(stream,values,xq,xs,outputs,2048));
            check(a100_greedy_q(stream,xq,xs,head.w,head.scale,logits,tokens,outputs));
            return;
        }
#endif
        linear(values,head,logits,outputs);
        if((mode&3)==1) {
            max_word<<<dim3(128,outputs),256,0,stream>>>(logits,nullptr,vocab,partial,choice);
            max_word<<<dim3(1,outputs),256,0,stream>>>(partial,choice,128,nullptr,tokens);
        }
    }

    void execute(const Row *input,const BF *ng,int batch,int len,int tail,int outputs,int mode,void *result,Poll poll,const void *job) {
        int n=batch*len,m=n+tail;
        if(tail<0 || (tail && !(mode&136))) throw std::runtime_error("invalid prompt tail");
        if(m<=0 || m>chunk || outputs>m || outputs>limit || ((mode&64) && !tail)) throw std::runtime_error("invalid batch");
        arrange(m);
        Group pack{};
        int2 parts[64];
        if(mode&128) {
            pack.spans=spans;
            for(int i=n;i<m;) {
                int end=i+1;
                while(end<m && input[end].slot==input[i].slot) ++end;
                if(pack.count>=std::min(slots,64) || input[end-1].pos>=2048)
                    throw std::runtime_error("invalid prompt group");
                pack.width=std::max(pack.width,end-i);
                parts[pack.count++]={i-n,end-i};
                i=end;
            }
            if(pack.count<2 || (batch>0)!=bool(mode&8)) throw std::runtime_error("invalid group size");
            check(cudaMemcpyAsync(spans,parts,pack.count*sizeof(int2),cudaMemcpyHostToDevice,stream));
        } else if(!batch) throw std::runtime_error("missing batch");
        if((mode&12) && !drafting) throw std::runtime_error("DFlash2 disabled");
        if((mode&8) && (len<2 || len>8 || batch<1 || batch>64 || batch>draft.max_batch || outputs!=n+((mode&64)?std::max(1,pack.count):0) || (!tail && (mode&20))))
            throw std::runtime_error("invalid verification");
        if((mode&32) || (!tail && (mode&16))) {
            if(batch!=1 || outputs>1 || input[0].slot<0 || input[0].slot>=slots)
                throw std::runtime_error("invalid prefix cache request");
            if(mode&32) {
                if(len!=1 || outputs!=1 || (mode&28)) throw std::runtime_error("invalid prefix readout");
                readout(hidden+input[0].slot*2048,1,mode);
                return complete(result,outputs,mode);
            }
        }
        int max_pos=0;
        for(int i=0;i<m;i++) max_pos=std::max(max_pos,input[i].pos+1);
        int stride=512;
#ifdef PERENCE_HOPPER
        if(len>=256 && max_pos/4>8192) stride=((max_pos/4+4095)/4096)*4096;
        else
#endif
            while(stride<max_pos/4) stride*=2;
        stride=std::min({stride,capacity/4,1<<18});
        work.forward(m,stride,outputs,(mode&8)?n:0);
        if(drafting) check(transitions.begin(stream,input,(mode&8)?batch:0,len,ssm));
        record_usage();
        check(cudaMemcpyAsync(rows,input,m*sizeof(Row),cudaMemcpyHostToDevice,stream));
        check(cudaMemcpyAsync(ngrams,ng,m*4096,cudaMemcpyHostToDevice,stream));
        if(job) {
            Prefill probe(poll,job,len);
            if(!forward(batch,len,tail,stride,outputs,mode,pack,&probe)) return;
        } else if(graphs && !pack.count && (m<=64 || (mode&8) || (batch==1 && len%128==0))) {
            uint64_t id=(((uint64_t(batch)*16384+len)*8192+tail)*524288+stride)*256+mode*2+(outputs==1);
            target_plans.run(stream,id,[&]{forward(batch,len,tail,stride,outputs,mode,pack);});
        } else forward(batch,len,tail,stride,outputs,mode,pack);
        if((mode&16) && !pack.count) {
            int i=tail?n:0;
            check(cudaMemcpyAsync(hidden+input[i].slot*2048,x+i*2048,2048*4,cudaMemcpyDeviceToDevice,stream));
        }
        complete(result,outputs,mode);
    }

    void complete(void *result,int outputs,int mode) {
        check(cudaGetLastError());
        if((mode&3)==3 && !result) return;
        if(outputs) {
            if((mode&3)==1) check(cudaMemcpyAsync(result,tokens,outputs*4,cudaMemcpyDeviceToHost,stream));
            else if((mode&3)==3) check(cudaMemcpyAsync(result,ranked,outputs*sizeof(Ranked),cudaMemcpyDeviceToHost,stream));
            else check(cudaMemcpyAsync(result,logits,size_t(outputs)*vocab*4,cudaMemcpyDeviceToHost,stream));
        }
        check(cudaStreamSynchronize(stream));
    }
};

static thread_local std::string last_error;

template<class F> int guard(F f) {
    try { f(); return 0; }
    catch(const std::exception &e) {last_error=e.what();return -1;}
}

#include "resume.cuh"

extern "C" const char *q4_native_error(){return last_error.c_str();}

extern "C" int q4_native_create(Engine **out,int fd,size_t offset,size_t bytes,const Entry *entries,
                           int count,int slots,int pages,int chunk,int graphs,size_t *memory,size_t *reserved) {
    return guard([&]{
        auto e=std::make_unique<Engine>();
        e->init(fd,offset,bytes,entries,count,slots,pages,chunk,[&]{
            e->setup(graphs&1,graphs&2,graphs&4);
#ifdef PERENCE_HOPPER
            if(graphs&1) hopper::prepare_projections<Device>(*e);
#endif
            if(graphs&1) e->target_plans.prime(e->stream,[&]{
                e->forward(1,std::min(chunk,64),0,std::min(512,e->capacity/4),1,e->drafting?5:1,{});
            });
        });
        size_t free_bytes,total;
        check(cudaMemGetInfo(&free_bytes,&total));
        if(free_bytes+e->initial_mapped<e->arena.reserved()+e->index.reserved()+e->states.reserved()+e->rings.reserved()+e->scratch.reserved()+e->work.reserved()+e->transitions.reserved())
            throw std::runtime_error("insufficient memory for requested context");
        *memory=e->total_bytes;
        reserved[0]=e->arena.reserved();
        reserved[1]=e->index.reserved();
        *out=e.release();
    });
}

extern "C" size_t q4_native_destroy(Engine *e,uint64_t *counts){
    counts[0]=e->target_plans.replays;
    counts[1]=e->draft_plans.replays;
    counts[2]=e->states.high_water();
    counts[3]=e->peak_mapped-e->initial_mapped;
    counts[4]=e->index.high_water();
    size_t peak=e->arena.high_water();
    delete e;
    return peak;
}

extern "C" int q4_native_map(Engine *e,int slot,int start,const int *pages,int count) {
    return guard([&]{
        if(count<1 || start<0 || count>4096-start) throw std::runtime_error("invalid attention map");
        int mapped[4096];
        e->map(slot,pages,mapped,count);
        check(cudaMemcpyAsync(e->pages+slot*4096+start,mapped,count*4,cudaMemcpyHostToDevice,e->stream));
        check(cudaStreamSynchronize(e->stream));
    });
}

extern "C" int q4_native_fork(Engine *e,int src,int dst,int old_page,int new_page) {
    return guard([&]{
        if(src>=0) {
            if(!e->states.active(src)) throw std::runtime_error("missing source state");
            e->acquire(dst);
        } else if(!e->states.active(dst)) return;
        if(e->drafting) e->transitions.fork(e->stream,e->ssm,src,dst);
        state_copy<<<dim3((state_words+conv_words+ple_words)/1024,30),256,0,e->stream>>>(
            e->ssm,e->conv,e->history,src,dst,e->slots);
        float *target=e->hidden+dst*2048;
        if(src<0) check(cudaMemsetAsync(target,0,2048*4,e->stream));
        else check(cudaMemcpyAsync(target,e->hidden+src*2048,2048*4,cudaMemcpyDeviceToDevice,e->stream));
        if(e->drafting){
            auto size=A100Draft::slot_values;
            auto dest=e->draft.ring+dst*size;
            if(src<0) check(cudaMemsetAsync(dest,0,size*sizeof(BF),e->stream));
            else check(cudaMemcpyAsync(dest,e->draft.ring+src*size,size*sizeof(BF),cudaMemcpyDeviceToDevice,e->stream));
        }
        if(new_page>=0) page_copy<<<dim3(128,10),256,0,e->stream>>>(
            e->kv,e->raw_keys,e->keys,old_page,new_page,nullptr,e->layer_span,e->arena.scales());
        check(cudaGetLastError());
        check(cudaStreamSynchronize(e->stream));
        if(src<0) e->release(dst);
    });
}

extern "C" int q4_native_scrub(Engine *e,const int *pages,int count) {
    return guard([&]{
        check(cudaMemcpyAsync(e->freed,pages,count*4,cudaMemcpyHostToDevice,e->stream));
        page_copy<<<dim3(128,10,count),256,0,e->stream>>>(e->kv,e->raw_keys,e->keys,-1,-1,e->freed,e->layer_span,e->arena.scales());
        check(cudaGetLastError());
        check(cudaStreamSynchronize(e->stream));
        e->arena.release(pages,count);
        e->index.release(pages,count);
    });
}

extern "C" int q4_native_rank(Engine *e,const Filter *filters,int count,const unsigned *masks,int words,Ranked *out){
    return guard([&]{
        if(count>e->limit || words>count*(vocab/32)) throw std::runtime_error("invalid filter size");
        check(cudaMemcpyAsync(e->filters,filters,count*sizeof(Filter),cudaMemcpyHostToDevice,e->stream));
        if(words) check(cudaMemcpyAsync(e->masks,masks,words*4,cudaMemcpyHostToDevice,e->stream));
        rank_target(e->stream,e->logits,e->filters,e->masks,e->parts,e->ranked,count);
        e->complete(out,count,3);
    });
}

extern "C" int q4_native_step(Engine *e,const Row *rows,const BF *ng,int batch,int len,int tail,int outputs,int mode,void *result,Poll poll,const void *job){
    return guard([&]{e->execute(rows,ng,batch,len,tail,outputs,mode,result,poll,job);});
}

extern "C" int q4_native_shortlist(Engine *e,const int *ids,int count,size_t *bytes) {
    return guard([&]{
        if(!e->drafting) throw std::runtime_error("DFlash2 disabled");
        check(e->draft.set_shortlist(*e,ids,count));
        *bytes=e->total_bytes;
    });
}

extern "C" int q4_native_propose(Engine *e,const Row *anchors,int batch,int steps,int shortlist,
                            const float *temps,const float *uniforms,int *out,int *ids,float *probs) {
    return guard([&]{
        int n=batch*steps;
        if(!e->drafting || batch<1 || batch>e->draft.max_batch || batch>64 || steps<1 || steps>7)
            throw std::runtime_error("invalid draft batch");
        e->work.propose(n);
        e->record_usage();
        check(cudaMemcpyAsync(e->rows,anchors,batch*sizeof(Row),cudaMemcpyHostToDevice,e->stream));
        if(temps) {
            check(cudaMemcpyAsync(e->temps,temps,batch*4,cudaMemcpyHostToDevice,e->stream));
            check(cudaMemcpyAsync(e->uniforms,uniforms,n*4,cudaMemcpyHostToDevice,e->stream));
        }
        auto propose=[&]{
            check(e->draft.propose(*e,e->rows,batch,steps,temps?e->temps:nullptr,temps?e->uniforms:nullptr,shortlist));
        };
        if(e->graphs) e->draft_plans.run(e->stream,((batch*8+steps)*2+shortlist)*2+bool(temps),propose);
        else propose();
        check(cudaMemcpyAsync(out,e->draft.tokens,n*4,cudaMemcpyDeviceToHost,e->stream));
        if(temps){
            check(cudaMemcpyAsync(ids,e->draft.ids,n*16*4,cudaMemcpyDeviceToHost,e->stream));
            check(cudaMemcpyAsync(probs,e->draft.probs,n*16*4,cudaMemcpyDeviceToHost,e->stream));
        }
        check(cudaStreamSynchronize(e->stream));
    });
}

extern "C" int q4_native_commit(Engine *e,const int *take,int batch,int len) {
    return guard([&]{
        if(!e->drafting || batch<1 || batch>64 || batch>e->draft.max_batch || len<2 || len>8)
            throw std::runtime_error("invalid commit batch");
        int positions[512],count=0,m=batch*len;
        for(int i=0;i<batch;i++){
            if(take[i]<1 || take[i]>len) throw std::runtime_error("invalid committed length");
            for(int j=0;j<take[i];j++) positions[count++]=i*len+j;
        }
        auto s=e->stream;
        check(cudaMemcpyAsync(e->accepted,take,batch*4,cudaMemcpyHostToDevice,s));
        e->transitions.commit(len,batch,take);
        commit_history<<<dim3(32,31,batch),256,0,s>>>(e->rows,e->accepted,len,e->slots,m,
            e->conv,e->history,e->convolutions,e->lexical);
        if(m==count) check(e->draft.ingest(*e,e->rows,e->taps,count));
        else {
            check(cudaMemcpyAsync(e->positions,positions,count*4,cudaMemcpyHostToDevice,s));
            compact_taps<<<dim3(5,count),256,0,s>>>(e->rows,e->positions,e->taps,e->committed,e->bf_input);
            check(e->draft.ingest(*e,e->committed,e->bf_input,count));
        }
        check(cudaStreamSynchronize(s));
    });
}

extern "C" int q4_native_image(Engine *e,const a100_vision::Frame *frames,int count,int h,int w,int offset) {
    return guard([&]{
        if(offset<0 || offset>8192) throw std::runtime_error("invalid image offset");
        if(!frames) {
            e->vision.scrub(*e);
            check(cudaMemsetAsync(e->images,0,offset*2048*sizeof(float),e->stream));
        } else {
            if(count<1 || count>4 || h<2 || w<2 || h>4096/w/count || offset>8192-count*h*w/4)
                throw std::runtime_error("too many image tokens");
            e->work.image(count*h*w,offset);
            e->record_usage();
            e->vision.encode_rgb(*e,frames,count,h,w);
            check(cudaMemcpyAsync(e->images+offset*2048,e->vision.output,count*h*w*2048,cudaMemcpyDeviceToDevice,e->stream));
        }
        check(cudaStreamSynchronize(e->stream));
    });
}
