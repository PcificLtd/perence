#include "../kernels/vision.cuh"
#include <array>
#include <cassert>
#include <chrono>
#include <cstdio>
#include <random>

using Bytes=std::vector<uint8_t>;
using Floats=std::vector<float>;

static float rounded(float x) {
    volatile float y=x;
    return y;
}

struct Tap {
    int start;
    Floats weights;
    Tap(int i,int source,int target) {
        float scale=float(source)/target;
        float radius=std::max(scale,1.f);
        float center=(i+.5f)*scale;
        start=std::clamp(int(floorf(center-2*radius)),0,source-1);
        int end=std::clamp(int(ceilf(center+2*radius)),start+1,source);
        float sum=0;
        for(int j=start;j<end;j++){
            float x=std::abs((j-(center-.5f))/radius),u=rounded(x*x),v=rounded(u*x);
            float a=x<1?rounded(9*v)-rounded(15*u)+6:x<2?rounded(-3*v)+rounded(15*u)-rounded(24*x)+12:0;
            weights.push_back(a/6);
            sum+=weights.back();
        }
        for(auto &w:weights) w/=sum;
    }
};

static Floats reference(const Bytes &rgb,int sh,int sw,int h,int w) {
    int rows=h*16,cols=w*16;
    Floats vertical(rows*sw*3),patches(h*w*1536);
    for(int y=0;y<rows;y++){
        Tap tap(y,sh,rows);
        for(int x=0;x<sw*3;x++) {
            float sum=0;
            for(size_t i=0;i<tap.weights.size();i++)
                sum+=rounded(tap.weights[i]*rgb[(tap.start+i)*sw*3+x]);
            vertical[y*sw*3+x]=sum;
        }
    }
    for(int x=0;x<cols;x++){
        Tap tap(x,sw,cols);
        for(int y=0;y<rows;y++) for(int c=0;c<3;c++) {
            float sum=0;
            for(size_t i=0;i<tap.weights.size();i++)
                sum+=rounded(tap.weights[i]*vertical[(y*sw+tap.start+i)*3+c]);
            float value=(std::clamp(roundf(sum),0.f,255.f)/255.f-.5f)/.5f;
            int patch=(y/32*(w/2)+x/32)*4+(y/16%2)*2+x/16%2;
            int off=patch*1536+c*512+y%16*16+x%16;
            patches[off]=patches[off+256]=value;
        }
    }
    return patches;
}

int main(){
    Device d;
    check(cudaStreamCreateWithFlags(&d.stream,cudaStreamNonBlocking));
    A100Vision v;
    v.output=d.alloc<float>(A100Vision::scratch_words);
    auto test=[&](const Bytes &rgb,int sh,int sw,int h,int w,const Floats &expected,bool rust) {
        auto run=[&]{v.prepare_rgb(d,rgb.data(),sh,sw,h,w);check(cudaStreamSynchronize(d.stream));};
        run();
        std::vector<BF> got(h*w*1536);
        check(cudaMemcpy(got.data(),v.work,got.size()*2,cudaMemcpyDeviceToHost));
        int changed=0;
        for(size_t i=0;i<got.size();i++){
            auto target=BF(expected[i]);
            if(memcmp(&got[i],&target,2)) {
                if(!changed) fprintf(stderr,"i=%zu expected=%.9g got=%.9g\n",i,float(target),float(got[i]));
                ++changed;
            }
        }
        std::array<float,13> elapsed;
        for(auto &time:elapsed){
            auto start=std::chrono::steady_clock::now();
            run();
            time=std::chrono::duration<float,std::micro>(std::chrono::steady_clock::now()-start).count();
        }
        std::sort(elapsed.begin(),elapsed.end());
        printf("{\"src_h\":%d,\"src_w\":%d,\"h\":%d,\"w\":%d,\"rust\":%d,\"p50_us\":%.3f,\"changed\":%d}\n",sh,sw,h,w,int(rust),elapsed[6],changed);
        fflush(stdout);
        assert(!changed);
        v.scrub(d);
        check(cudaStreamSynchronize(d.stream));
    };
    std::mt19937 rng(83667);
    for(auto hw:std::array<std::array<int,4>,10>{{
        {1,1,2,2},{2,3,2,8},{101,77,6,10},{260,400,16,26},{513,771,32,48},
        {1024,1024,64,64},{288,864,6,18},{1536,3072,32,64},
        {31,98304,2,2048},{98304,31,2048,2}
    }}){
        auto [sh,sw,h,w]=hw;
        Bytes rgb(sh*sw*3);
        for(auto &x:rgb) x=uint8_t(rng());
        test(rgb,sh,sw,h,w,reference(rgb,sh,sw,h,w),false);
    }
    uint8_t one=0;
    for(auto hw:std::array<std::array<int,4>,9>{{
        {0,1,2,2},{1,-1,2,2},{97,95,2,2},{96,97,2,2},{1,1,64,66},{1,1,4,5},
        {1,1,2,0},{1,1,0,2},{1,1,2,2147483646}
    }}){
        auto [sh,sw,h,w]=hw;
        bool invalid=false;
        try {v.prepare_rgb(d,&one,sh,sw,h,w);} catch(const std::invalid_argument&) {invalid=true;}
        assert(invalid);
    }
    int sh,sw,h,w;
    while(fread(&sh,4,1,stdin)==1) {
        if(fread(&sw,4,1,stdin)!=1 || fread(&h,4,1,stdin)!=1 || fread(&w,4,1,stdin)!=1) return 1;
        assert(h>=2 && h<=2048 && w>=2 && w<=2048 && h*w<=4096);
        assert(sh>0 && sh<=48*h && sw>0 && sw<=48*w);
        Bytes rgb(sh*sw*3);
        Floats expected(h*w*1536);
        if(fread(rgb.data(),1,rgb.size(),stdin)!=rgb.size()) return 1;
        if(fread(expected.data(),4,expected.size(),stdin)!=expected.size()) return 1;
        test(rgb,sh,sw,h,w,expected,true);
    }
    assert(feof(stdin));
}
