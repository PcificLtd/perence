#include "../kernels/attention.cuh"
#include <algorithm>
#include <cassert>
#include <cstdio>
#include <cstring>
#include <cmath>
#include <numeric>
#include <vector>

template<typename T>
T* buf(size_t n,float value) {
    T *x=nullptr;
    assert(cudaMallocManaged(&x,n*sizeof(T))==cudaSuccess);
    std::fill_n(x,n,T(value));
    return x;
}

void setup_index(Row *rows,int *map,float *ix,BF *w,BF *raw,BF *blocks,int m) {
    auto *scores=buf<float>(m*576,0.f);
    auto *top=buf<int>(m*512,-1);
    launch_index(nullptr,rows,map,ix,w,w,raw,blocks,m,m,576,scores,top);
    cudaFree(scores);
    cudaFree(top);
}

float query_value(const float *query,int c) {
    const BF *pair=reinterpret_cast<const BF*>(query+sparse80::query_column(c));
    int index=(c&1)+(c&8)/4;
    return float(pair[index])+float(pair[index+4]);
}

void check_positions() {
    Row *rows=nullptr;
    assert(cudaMallocManaged(&rows,8*sizeof(Row))==cudaSuccess);
    int *map=buf<int>(4096,0);
    map[0]=1;
    float *qkv=buf<float>(8*9216,1.f),*query=buf<float>(8*4096,0.f),*ix=buf<float>(8*640,1.f);
    BF *cache=buf<BF>(512*1024,0.f),*w=buf<BF>(256,0.f);
    BF *raw=buf<BF>(512*raw_width,0.f),*blocks=buf<BF>(512*32,0.f);
    for (int i=0;i<8;i++) {
        rows[i]={};
        rows[i].pos=i+252;
        rows[i].rope=i<4?119:1048560+i;
        rows[i].reserved=i<4? ((3<<16)|(5+i)):0;
    }
    qkv_store<<<dim3(18,8),128>>>(rows,map,qkv,w,w,query,cache);
    setup_index(rows,map,ix,w,raw,blocks,2);
    setup_index(rows+2,map,ix+2*640,w,raw,blocks,6);
    assert(cudaDeviceSynchronize()==cudaSuccess);
    double q_error=0,index_error=0,k_error=0,group_error=0;
    for (int i=0;i<8;i++) for(int c=0;c<64;c++) {
        int pair=c%32,axis=pair%3;
        int pos=rows[i].rope+(i<4?(axis==1?3:axis==2?5+i:0):0);
        double angle=pos*std::pow(1e7,-pair/32.);
        double target=(cos(angle)+(c>=32?1.:-1.)*sin(angle))/sqrt(1.+1e-6);
        double group_angle=(i<4?(119+(axis==1?3:axis==2?5:0)):1048564)*std::pow(1e7,-pair/32.);
        double compressed=(cos(group_angle)+(c>=32?1.:-1.)*sin(group_angle))/sqrt(1.+1e-6);
        int phys=map[rows[i].pos/256]*256+rows[i].pos%256;
        for(int h=0;h<16;h++) q_error=std::max(q_error,std::abs(query[i*4096+h*256+c]-target));
        for(int h=0;h<4;h++) {
            double value=query_value(ix+i*640+h*128,c);
            index_error=std::max(index_error,std::abs(value-target));
        }
        for(int h=0;h<2;h++) k_error=std::max(k_error,std::abs(float(cache[phys*1024+h*256+c])-target));
        group_error=std::max(group_error,std::abs(float(blocks[key_column(phys/4*128+c)])-compressed));
    }
    printf("rotary errors q=%g index=%g k=%g compressed=%g\n",q_error,index_error,k_error,group_error);
    assert(q_error<1e-5 && index_error<1e-5 && k_error<0.004 && group_error<0.004);
    cudaFree(rows);cudaFree(map);cudaFree(qkv);cudaFree(query);cudaFree(ix);
    cudaFree(cache);cudaFree(w);cudaFree(raw);cudaFree(blocks);
}

void check_selection(int stride) {
    constexpr int m=22;
    static_assert(sizeof(sparse80::Candidates)==16656);
    cudaFuncAttributes attr;
    assert(cudaFuncGetAttributes(&attr,sparse80::compact)==cudaSuccess);
    assert(!attr.localSizeBytes && attr.numRegs<=48);
    assert(cudaFuncGetAttributes(&attr,select_groups)==cudaSuccess);
    assert(!attr.localSizeBytes && attr.numRegs<=96);
    Row *rows=nullptr;
    assert(cudaMallocManaged(&rows,m*sizeof(Row))==cudaSuccess);
    size_t words=size_t(stride)*m+selection_words(m,stride);
    float *scores=buf<float>(words+32,1234567.f);
    int *top=buf<int>(m*512+32,-1);
    const int counts[]={513,1025,10237,16384,32768,65536,131075,262144,262143,55000,131072,72215};
    std::vector<int> expected;
    for(int i=0;i<m;i++) {
        int n=i<12?std::min(stride,counts[i]):i==21?512:stride-i;
        rows[i]={};rows[i].pos=n*4-1;
        float *s=scores+i*stride;
        for(int j=0;j<n;j++){
            s[j]=i%3==0?0.f:i%3==1?float((j*877)%407):float(sin(0.135*j)+2.);
            if(i==3) s[j]=j%137==19 ? 1.f : j%2 ? -0.f : 0.f;
            if(i==8) s[j]=j%439==0 ? float(50+j%3) : .00001f*float(j);
            if(i==9) s[j]=float(j%7)*1024.f;
            if(i==10) s[j]=float(j%1024)*.000001f;
            if(i==11) s[j]=j<512 ? 2000.f : 2.f;
            if(i==12 || i==13) s[j]=j<2048+i-12?32.f+.25f*float(j%17==1):1.f;
            if(i==14) s[j]=j<509?64.f:32.f;
            if(i==15) s[j]=j<490?32.25f:32.f;
            if(i==16) s[j]=32.f+float((unsigned(j)*0x7856a219u)>>16)/65536.f;
            if(i==17) s[j]=j<n-511?0.f:24.f;
            if(i==18) s[j]=float(1+j%9)*1.e-6f;
            if(i==19) s[j]=j<510?4096.f:j<1600?511.f:0.f;
            if(i==20) s[j]=j<211?41.f:j<701?32.f+float(j%127)/128.f:1.f;
        }
        std::vector<int> ref(n);
        std::iota(ref.begin(),ref.end(),0);
        std::partial_sort(ref.begin(),ref.begin()+512,ref.end(),[s](int a,int b){
            return s[a]==s[b]?a<b:s[a]>s[b];
        });
        ref.resize(512);
        std::sort(ref.begin(),ref.end());
        if(n<=512) std::fill(ref.begin(),ref.end(),-1);
        expected.insert(expected.end(),ref.begin(),ref.end());
    }
    for(int run=0;run<3;run++){
        std::fill_n(top,m*512,-1);
        launch_select(nullptr,rows,scores,m,stride,top);
        assert(cudaDeviceSynchronize()==cudaSuccess);
        int errors=0;
        for(int i=0;i<m*512;i++) errors+=top[i]!=expected[i];
        printf("stable chronological selection stride=%d errors=%d\n",stride,errors);
        assert(!errors);
        for(int j=0;j<32;j++) assert(top[m*512+j]==-1 && scores[words+j]==1234567.f);
        if(stride>4096) {
            auto *sets=reinterpret_cast<const sparse80::Candidates*>(
                scores+size_t(stride)*m+size_t(m)*((stride+4095)/4096)*256);
            assert(sets[0].count==0);
            assert(sets[12].count==2048 && sets[13].count==2049);
            assert(sets[14].rank==3 && sets[15].rank==512);
            assert(sets[20].rank==301 && sets[20].count==701);
        }
    }
    cudaFree(rows);cudaFree(scores);cudaFree(top);
}

void check_causal_scores() {
    for(int tile:{0,16,64,1048560,2621424}) for(int g=0;g<8;g++) for(int x=0;x<4;x++) {
        for(int k=0;k<128;k+=16) for(int j=0;j<8;j++) {
            int row=tile+g+4*(j&2);
            int column=k+2*x+(j&1)+2*(j&4);
            assert(key_column(row*128+column)==tile*128+g*256+k*2+x*8+j);
        }
    }
    constexpr int stride=704,batches=2,maxlen=33;
    Row *rows=nullptr;
    assert(cudaMallocManaged(&rows,sizeof(Row)*batches*maxlen)==cudaSuccess);
    auto *pages=buf<int>(batches*4096,-1);
    auto *keys=buf<BF>(batches*stride*10*128,0.f);
    auto *ix=buf<float>(batches*maxlen*640,0.f);
    auto *scores=buf<float>(batches*maxlen*stride+16,-1.f);
    for(int b=0;b<batches;b++) {
        for(int p=0;p<11;p++){
            int physical_page=10*((p*7+5)%11+b*11)+9;
            pages[b*4096+p]=physical_page;
            for(int j=0;j<64;j++){
                int group=physical_page*64+j;
                keys[key_column(group*128)]=BF(p*64+j+1);
            }
        }
    }
    for(int len:{1,2,3,4,7,8,9,15,16,17,31,32,33}) {
        int m=batches*len;
        for(int i=0;i<m;i++){
            auto &r=rows[i];
            r={};
            r.slot=i/len;
            r.pos=(r.slot?2561:2311)-len+1+i%len;
            reinterpret_cast<BF*>(ix+640*i)[0]=BF(i+1);
        }
        std::fill_n(scores,m*stride+16,-1.f);
        launch_scores(nullptr,rows,pages,keys,ix,m,len,stride,scores);
        assert(cudaDeviceSynchronize()==cudaSuccess);
        int errors=0;
        for(int i=0;i<m;i++) {
            int groups=(rows[i].pos+1)/4;
            for(int j=0;j<stride;j++) {
                float expected=j<groups?float(BF(j+1))*(i+1):-1.f;
                errors+=scores[i*stride+j]!=expected;
            }
        }
        for(int j=0;j<16;j++) errors+=scores[m*stride+j]!=-1.f;
        printf("causal score len=%d errors=%d\n",len,errors);
        assert(!errors);
    }
    cudaFree(rows);cudaFree(pages);cudaFree(keys);cudaFree(ix);cudaFree(scores);
}

void check_fused_scores(int len,int stride) {
    cudaFuncAttributes attr;
    assert(cudaFuncGetAttributes(&attr,sparse80::matrix_scores<16,2,2,true>)==cudaSuccess);
    assert(!attr.localSizeBytes && attr.numRegs<=128);
    constexpr int batch=3;
    int m=batch*len,tiles=(stride+4095)/4096;
    const int ends[batch]={stride*4-3,std::min(16384*4+37,stride*2+37),2111};
    size_t span=size_t(m)*stride,words=span+selection_words(m,stride);
    Row *rows=nullptr;
    assert(cudaMallocManaged(&rows,m*sizeof(Row))==cudaSuccess);
    auto *pages=buf<int>(batch*4096,-1);
    auto *keys=buf<BF>(size_t(batch)*stride*128,0.f);
    auto *ix=buf<float>(m*640,0.f);
    auto *plain=buf<float>(words+32,-1.f),*fused=buf<float>(words+32,-1.f);
    auto *ref=buf<int>(m*512,-1),*top=buf<int>(m*512,-1);
    for(int b=0;b<batch;b++) {
        for(int j=0;j<stride/64;j++) pages[b*4096+j]=(j*17+5)%(stride/64)+b*(stride/64);
        for(int j=0;j<stride;j++) for(int k=0;k<8;k++) {
            int pattern=b==1?j%11:j;
            float v=float(((pattern*211+k*137)%127)-63)/64.f;
            keys[key_column((b*stride+j)*128+k)]=BF(v);
        }
        for(int j=0;j<len;j++) {
            int i=b*len+j;
            rows[i]={};
            rows[i].slot=b;
            rows[i].pos=ends[b]-len+j;
            auto *q=reinterpret_cast<BF*>(ix+i*640);
            if(j%17) for(int h=0;h<4;h++) for(int k=0;k<8;k++) {
                float v=float((i*7+h*13+k*3)%29-14);
                q[h*256+(k/2)*8+k%2]=BF(v);
                q[h*256+(k/2)*8+4+k%2]=BF(v/1024.f);
            }
        }
    }
    launch_scores(nullptr,rows,pages,keys,ix,m,len,stride,plain);
    launch_select(nullptr,rows,plain,m,stride,ref);
    bool counted=launch_scores(nullptr,rows,pages,keys,ix,m,len,stride,fused,true);
    assert(counted);
    launch_select(nullptr,rows,fused,m,stride,top,counted);
    assert(cudaDeviceSynchronize()==cudaSuccess);
    assert(std::equal(plain,plain+span,fused));
    assert(std::equal(ref,ref+m*512,top));
    auto *a=reinterpret_cast<int*>(plain+span),*b=reinterpret_cast<int*>(fused+span);
    for(int i=0;i<m;i++) if((rows[i].pos+1)/4>512)
        assert(std::equal(a+i*tiles*256,a+(i+1)*tiles*256,b+i*tiles*256));
    for(int i=0;i<32;i++) assert(fused[words+i]==-1.f);
    printf("fused scores, histograms, stable selections match across %d rows, regs=%d\n",m,attr.numRegs);
    cudaFree(rows);cudaFree(pages);cudaFree(keys);cudaFree(ix);
    cudaFree(plain);cudaFree(fused);cudaFree(ref);cudaFree(top);
}

void check_panel_bounds() {
    for(int chunk:{1,7,64,239,240,241,255,256,257,512,1024,2048,4096,8192}) {
        for(int pages=1;pages<=4096;pages++) {
            int max_stride=pages*64;
            size_t capacity=attention_words(pages*256,chunk);
            assert(capacity>=size_t(2<<20) && capacity<=size_t(608)*248320);
            for(int bound=512;;bound*=2) {
                int stride=std::min(bound,max_stride);
                int rows=std::min(chunk,score_panel(stride));
                assert(rows>=std::min(chunk,512));
                assert(size_t(rows)*stride+selection_words(rows,stride)<=capacity);
                if(stride==max_stride) break;
            }
        }
    }
}

void check_panels() {
    check_panel_bounds();
    constexpr int capacity=131072,stride=capacity/4;
    constexpr int len=score_panel(stride)+3,m=2*len;
    Row *rows=nullptr;
    assert(cudaMallocManaged(&rows,m*sizeof(Row))==cudaSuccess);
    int *map=buf<int>(2*4096,-1),*top=buf<int>(m*512,-1),*ref=buf<int>(m*512,-1);
    float *ix=buf<float>(m*640,1.f);
    size_t needed=attention_words(capacity,m);
    assert(needed<size_t(m)*stride);
    float *scores=buf<float>(needed+64,-1.f),*direct=buf<float>(size_t(m)*stride,0.f);
    BF *blocks=buf<BF>(capacity*32,0.f),*raw=buf<BF>(capacity*raw_width,0.f),*w=buf<BF>(128,0.f);
    for(int j=0;j<capacity*32;j++){
        unsigned u=unsigned(j)*0x9e3779b9u;
        blocks[j]=BF(float(int((u^(u>>17))%257)-128)/128.f);
    }
    for(int i=0;i<m;i++) {
        rows[i]={};
        rows[i].slot=i/len;
        rows[i].pos=(i<len?65536:32768)+i%len;
        rows[i].rope=rows[i].pos;
    }
    for(int p=0;p<320;p++) map[p]=192+(p*137)%320;
    for(int p=0;p<192;p++) map[4096+p]=p;
    launch_index(nullptr,rows,map,ix,w,w,raw,blocks,m,len,stride,scores,top);
    launch_scores(nullptr,rows,map,blocks,ix,m,len,stride,direct);
    select_groups<<<m,256>>>(rows,direct,stride,ref);
    assert(cudaDeviceSynchronize()==cudaSuccess);
    for(int i=0;i<64;i++) assert(scores[needed+i]==-1.f);
    assert(std::equal(top,top+m*512,ref));
    for(int i=0;i<m;i+=17) {
        launch_scores(nullptr,rows+i,map,blocks,ix+i*640,1,1,stride,scores);
        assert(cudaDeviceSynchronize()==cudaSuccess);
        int count=(rows[i].pos+1)/4;
        assert(std::equal(scores,scores+count,direct+i*stride));
    }
    double error=0.;
    for(int i=0;i<m;i++) for(int c=0;c<64;c++) {
        double a=rows[i].rope*std::pow(1.e7,-(c%32)/32.);
        double target=(cos(a)+(c<32?-1.:1.)*sin(a))/sqrt(1.+1.e-6);
        double got=query_value(ix+i*640,c);
        error=std::max(error,std::abs(got-target));
    }
    printf("packed query error=%g bounded score words=%zu\n",error,needed);
    assert(error<3.e-5);
    cudaFree(rows);cudaFree(map);cudaFree(ix);cudaFree(top);cudaFree(ref);cudaFree(scores);
    cudaFree(direct);cudaFree(blocks);cudaFree(raw);cudaFree(w);
}

__global__ void initialize_attention(float *query,BF *cache,int tokens) {
    for(int i=blockIdx.x*256+threadIdx.x;i<tokens*1024;i+=gridDim.x*256){
        unsigned u=unsigned(i)*0x75a952abu;
        float value=float(int((u^(u>>12))&511)-256)/256.f;
        cache[i]=BF(value);
        if(i<1024*4096) query[i]=value;
    }
}

void check_batched_attention() {
    constexpr int capacity=170*256;
    auto *pages=buf<int>(241*4096,-1),*top=buf<int>(1024*512,-1);
    auto *cache=buf<BF>(size_t(capacity)*1024,0.f);
    auto *query=buf<float>(1024*4096,0.f),*qkv=buf<float>(1024*9216,0.f);
    auto *ref=buf<float>(1024*4096,0.f),*out=buf<float>(1024*4096,0.f);
    Row *rows=nullptr;
    assert(cudaMallocManaged(&rows,sizeof(Row)*1024)==cudaSuccess);
    for(int b=0;b<241;b++) for(int p=0;p<4096;p++) pages[b*4096+p]=10*((b*3+p*7)%17);
    initialize_attention<<<1024,256>>>(query,cache,capacity);
    assert(cudaDeviceSynchronize()==cudaSuccess);
    struct Shape {int batch,len,stride;};
    constexpr Shape cases[]={{241,1,512},{129,2,512},{83,3,512},{65,4,512},{51,5,512},
        {37,7,512},{33,8,512},{29,9,512},{17,16,512},{9,31,512},{1,257,512},
        {192,4,512},{96,8,512},{3,259,512},{1,1024,512},{33,8,65536},{3,257,65536}};
    int ends[]={2051,1,257,2003,512,2048,1025};
    BF *layer=cache+9*256*1024;
    for(auto shape:cases) {
        int m=shape.batch*shape.len;
        for(int i=0;i<m;i++){
            int b=i/shape.len,end=std::max(shape.len,ends[b%7]);
            if(shape.stride>512 && b%3) end=131075+b*23;
            rows[i]={};
            rows[i].slot=shape.batch-1-b;
            rows[i].pos=end-shape.len+i%shape.len;
            int groups=(rows[i].pos+1)/4;
            for(int j=0;j<512;j++) top[i*512+j]=groups>512?j*(groups-1)/511:-1;
        }
        assert(cudaMemset(out,0xff,m*4096*sizeof(float))==cudaSuccess);
        sparse80::grouped<false><<<m*2,32>>>(rows,pages,qkv,query,layer,top,ref,nullptr);
        launch_attention(nullptr,rows,pages,qkv,query,layer,top,out,m,shape.len,shape.stride,nullptr);
        assert(cudaDeviceSynchronize()==cudaSuccess);
        assert(std::equal(ref,ref+m*4096,out));
    }
    puts("PASS staggered and ragged dense and sparse batches on interleaved physical pages");
    cudaFree(rows);cudaFree(pages);cudaFree(cache);cudaFree(top);
    cudaFree(qkv);cudaFree(query);cudaFree(ref);cudaFree(out);
}

template<class F>
float measure_slices(F f) {
    cudaEvent_t begin,end;
    assert(cudaEventCreate(&begin)==cudaSuccess);
    assert(cudaEventCreate(&end)==cudaSuccess);
    f();
    assert(cudaEventRecord(begin)==cudaSuccess);
    for(int i=0;i<16;i++) f();
    assert(cudaEventRecord(end)==cudaSuccess);
    assert(cudaEventSynchronize(end)==cudaSuccess);
    float ms=0;
    assert(cudaEventElapsedTime(&ms,begin,end)==cudaSuccess);
    assert(cudaEventDestroy(begin)==cudaSuccess);
    assert(cudaEventDestroy(end)==cudaSuccess);
    return ms*62.5f;
}

void check_slices() {
    constexpr int capacity=170*256;
    auto *pages=buf<int>(64*4096,-1),*top=buf<int>(1024*512,-1);
    auto *cache=buf<BF>(size_t(capacity)*1024,0.f);
    auto *query=buf<float>(1024*4096,0.f),*qkv=buf<float>(1024*9216,0.f);
    auto *ref=buf<float>(1024*4096,0.f),*out=buf<float>(1024*4096,0.f);
    auto *scratch=buf<float>((2<<20)+16,-1.f);
    Row *rows=nullptr;
    assert(cudaMallocManaged(&rows,sizeof(Row)*1024)==cudaSuccess);
    for(int b=0;b<64;b++) for(int j=0;j<4096;j++) pages[b*4096+j]=10*((b*3+j*7)%17);
    for(int i=0;i<1024*9216;i++) qkv[i]=float(int(unsigned(i)*0x85ebca77u>>20)-2048)/1024.f;
    initialize_attention<<<1024,256>>>(query,cache,capacity);
    assert(cudaDeviceSynchronize()==cudaSuccess);
    cudaFuncAttributes attr{};
    assert(cudaFuncGetAttributes(&attr,sparse80::grouped<true,4>)==cudaSuccess);
    assert(attr.localSizeBytes==0);
    for(int m:{1,4,8,16,32,64,96,97,120,121,128,180,184,216,217,240,256,512,1024}) {
        auto before=[&] {
            for(int i=0;i<m;i+=120) {
                int count=std::min(120,m-i);
                float2 *stats=reinterpret_cast<float2*>(scratch+count*16*4*256);
                sparse80::grouped<true><<<dim3(2*count,4),32>>>(rows+i,pages,qkv+i*9216,query+i*4096,
                    cache,top+i*512,scratch,stats);
                sparse80::merge<<<count*16,256>>>(rows+i,qkv+i*9216,scratch,stats,ref+i*4096,4);
            }
        };
        auto after=[&] {sparse80::short_attention(nullptr,rows,pages,qkv,query,cache,top,out,m,scratch);};
        for(int length:{1,16,48,64,65,127,256,1025,2048,2051}) {
            for(int i=0;i<m;i++) {
                rows[i]={};
                rows[i].slot=i%64;
                rows[i].pos=length-1-std::min(length-1,i%9);
            }
            assert(cudaMemset(out,0xff,m*4096*sizeof(float))==cudaSuccess);
            float old_us=measure_slices(before);
            float new_us=measure_slices(after);
            assert(!std::memcmp(ref,out,size_t(m)*4096*sizeof(float)));
            if(m<=240) {
                launch_attention(nullptr,rows,pages,qkv,query,cache,top,out,m,1,1024,scratch);
                assert(cudaDeviceSynchronize()==cudaSuccess);
                assert(!std::memcmp(ref,out,size_t(m)*4096*sizeof(float)));
            }
            for(int j=0;j<16;j++) assert(scratch[(2<<20)+j]==-1.f);
            printf("rows=%d len=%d old=%.4f new=%.4f\n",m,length,old_us,new_us);
        }
    }
    cudaFree(rows);cudaFree(pages);cudaFree(cache);cudaFree(top);
    cudaFree(qkv);cudaFree(query);cudaFree(ref);cudaFree(out);cudaFree(scratch);
}

int main(int argc,char **argv){
    setbuf(stdout,nullptr);
    if(argc==1 || argv[1][0]=='z') check_slices();
    if(argc==1 || argv[1][0]=='p') check_positions();
    if(argc==1 || argv[1][0]=='s')
        for(int stride:{576,1024,2048,4096,8192,65600,262144}) check_selection(stride);
    if(argc==1 || argv[1][0]=='b') check_panels();
    if(argc==1 || argv[1][0]=='c') check_causal_scores();
    if(argc==1 || argv[1][0]=='m') check_batched_attention();
    if(argc==1 || argv[1][0]=='f') {
        check_fused_scores(131,65600);
        check_fused_scores(1027,8192);
        check_fused_scores(1367,6144);
    }
    constexpr int count=2304;
    Row *rows=nullptr;
    assert(cudaMallocManaged(&rows,4*sizeof(Row))==cudaSuccess);
    int *map=buf<int>(4096,0);
    for(int j=0;j<9;j++) map[j]=8-j;
    float *qkv=buf<float>(4*9216,0.f),*query=buf<float>(4*4096,0.f),*ix=buf<float>(4*640,0.f);
    float *out=buf<float>(4*4096,-1.f),*scores=buf<float>(2<<20,0.f);
    int *top=buf<int>(4*512,-1);
    BF *cache=buf<BF>(size_t(count)*1024,0.f),*w=buf<BF>(256,0.f);
    BF *raw=buf<BF>(count*raw_width,0.f),*blocks=buf<BF>(count*32,0.f);
    for(int i=0;i<4;i++){
        rows[i]={};rows[i].pos=i; rows[i].rope=i;
        std::fill_n(qkv+9216*i+8704,512,float(i+1));
    }
    for (int j=0;j<2;j++){
        if(j==1){
            rows[0].pos=2053;
            for(int i=0;i<514;i++) scores[i]=float(i);
            select_groups<<<1,256>>>(rows,scores,576,top);
            assert(cudaDeviceSynchronize()==cudaSuccess);
            for(int i=0;i<512;i++) assert(top[i]==i+1);
            rows[0].pos=0;
        }
        qkv_store<<<dim3(18,4),128>>>(rows,map,qkv,w,w,query,cache);
        setup_index(rows,map,ix,w,raw,blocks,4);
        launch_attention(nullptr,rows,map,qkv,query,cache,top,out,4,4,512,scores);
        assert(cudaDeviceSynchronize()==cudaSuccess);
        for(int t=0;t<4;t++) for(int i=0;i<4096;i++) assert(fabsf(out[t*4096+i]-(t+2)*0.25f)<1e-5f);
    }
    puts("PASS causal attention, non-contiguous BF16 pages, exact top 512 compressed groups, tail");
    cudaFree(rows);cudaFree(map);cudaFree(qkv);cudaFree(query);cudaFree(ix);cudaFree(out);cudaFree(scores);
    cudaFree(top);cudaFree(cache);cudaFree(w);cudaFree(raw);cudaFree(blocks);
}
