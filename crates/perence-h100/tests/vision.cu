#define PERENCE_HOPPER
#include "../kernels/linear.cuh"
#include "../kernels/experts.cuh"
#include "../../perence-a100/kernels/vision.cuh"
#include <array>
#include <cassert>
#include <cstring>

static void verify_frames(Device &d,A100Vision &v) {
    std::vector<uint8_t> data(2048*16*16*3);
    for(size_t i=0;i<data.size();i++) data[i]=uint8_t(i*29+i*i/259+i/17);
    for(auto [h,w]:std::array<std::pair<int,int>,12>{{{8,16},{12,12},{14,14},{16,16},{18,18},{16,26},
                                                      {16,32},{18,32},{20,32},{22,34},{32,30},{32,32}}}){
        int n=h*w;
        std::array<a100_vision::Frame,4> frames;
        for(int t=2;t<=4 && t*n<=2048;t++){
            std::vector<float> reference(t*n*512),result(reference.size());
            for(int j=0;j<t;j++) {
                frames[j]={data.data()+j*n*16*16*3,h*16-j,w*16-j};
                v.encode_rgb(d,&frames[j],1,h,w);
                check(cudaMemcpyAsync(reference.data()+j*n*512,v.output,n*2048,cudaMemcpyDeviceToHost,d.stream));
            }
            v.encode_rgb(d,frames.data(),t,h,w);
            check(cudaMemcpyAsync(result.data(),v.output,result.size()*sizeof(float),cudaMemcpyDeviceToHost,d.stream));
            check(cudaStreamSynchronize(d.stream));
            printf("reference patches=%d frames=%d\n",n,t);
            assert(!std::memcmp(reference.data(),result.data(),result.size()*sizeof(float)));
        }
    }
    bool rejected=false;
    a100_vision::Frame frame{data.data(),16,16};
    try {v.encode_rgb(d,&frame,2,64,64);} catch(const std::invalid_argument&){rejected=true;}
    assert(rejected);
    v.scrub(d);
    std::vector<float> check_words(2048*v.words_per_patch);
    check(cudaMemcpyAsync(check_words.data(),v.output,check_words.size()*sizeof(float),cudaMemcpyDeviceToHost,d.stream));
    check(cudaStreamSynchronize(d.stream));
    assert(std::all_of(check_words.begin(),check_words.end(),[](float f){return f==0.f;}));
}

#include "../../perence-a100/tests/vision_model.cu"
