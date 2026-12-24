#include "../kernels/vision.cuh"
#include <algorithm>
#include <array>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <vector>

using Vec=std::vector<float>;

struct Reference {
    Device &device;
    std::vector<BF> data;

    Reference(Device &dev,const char *file):device(dev) {
        std::ifstream input(file,std::ios::binary);
        input.exceptions(std::ifstream::badbit|std::ifstream::failbit);
        std::string name;
        size_t start=0,end=0;
        for(size_t offset,bytes;std::cin>>name>>offset>>bytes;) {
            assert(name.substr(0,13)=="model.visual.");
            if(!start || offset<start) start=offset;
            end=std::max(end,offset+bytes);
            device.tensors.emplace(name,Entry{nullptr,offset,bytes,0,1});
        }
        assert(device.tensors.size()==333 && end-start<1024ull*1024*1024);
        for(auto &entry:device.tensors) entry.second.offset-=start;
        data.resize((end-start)/2);
        input.seekg((2<<20)+start);
        input.read(reinterpret_cast<char*>(data.data()),end-start);
        device.weights=device.alloc<uint8_t>(end-start);
        check(cudaMemcpy(device.weights,data.data(),end-start,cudaMemcpyHostToDevice));
    }

    const BF *view(const std::string &name) {
        return data.data()+device.tensors.at("model.visual."+name).offset/2;
    }

    Vec linear(const Vec &x,const std::string &name,int in,int out) {
        const BF *w=view(name+".weight"),*b=view(name+".bias");
        int m=x.size()/in;
        Vec y(m*out);
        for(int o=0;o<out;o++) {
            double sum[4]={};
            for(int c=0;c<in;c++) {
                float wv=float(w[o*in+c]);
                for(int r=0;r<m;r++) sum[r]+=x[r*in+c]*wv;
            }
            for(int r=0;r<m;r++) y[r*out+o]=float(BF(float(sum[r])+float(b[o])));
        }
        return y;
    }

    Vec norm(const Vec &x,const std::string &name) {
        const BF *weight=view(name+".weight"),*bias=view(name+".bias");
        Vec y(x.size());
        for(int start=0;start<4*1152;start+=1152){
            double m=0,ss=0;
            for(int j=0;j<1152;j++) {
                double v=x[start+j];
                m+=v; ss+=v*v;
            }
            m/=1152;
            double inv=1./std::sqrt(ss/1152-m*m+1e-6);
            for(int j=0;j<1152;j++){
                float z=(x[start+j]-m)*inv*float(weight[j])+float(bias[j]);
                y[start+j]=float(BF(z));
            }
        }
        return y;
    }

    Vec attend(const Vec &qkv){
        Vec a=qkv, result(4*1152);
        for(int p=0;p<4;p++) for(int head=0;head<32;head++) for(int j=0;j<36;j++){
            int z=p*3456+head*72+j;
            double angle=(j<18?p/2:p%2)*std::pow(10000.,-(j%18)/18.);
            float c=std::cos(angle),s=std::sin(angle);
            a[z]=float(BF(qkv[z]*c-qkv[z+36]*s));
            a[z+36]=float(BF(qkv[z+36]*c+qkv[z]*s));
        }
        for(int p=0;p<4;p++) for(int h=0;h<16;h++){
            double e[4]={},mx=-INFINITY,n=0;
            for(int j=0;j<4;j++){
                for(int c=0;c<72;c++) e[j]+=a[p*3456+h*72+c]*a[j*3456+1152+h*72+c];
                e[j]/=std::sqrt(72.);
                mx=std::max(mx,e[j]);
            }
            for(double &z:e){z=std::exp(z-mx);n+=z;}
            for(int c=0;c<72;c++){
                float sum=0;
                for(int j=0;j<4;j++) sum+=a[j*3456+2304+h*72+c]*float(BF(float(e[j]/n)));
                result[p*1152+h*72+c]=float(BF(sum));
            }
        }
        return result;
    }

    Vec run(Vec x) {
        for(float &v:x) v=float(BF(v));
        x=linear(x,"patch_embed.proj",1536,1152);
        auto *pos=view("pos_embed.weight");
        for(int i=0;i<4;i++){
            int off=(i/2*48+i%2)*47*1152;
            for(int c=0;c<1152;c++) x[i*1152+c]=float(BF(x[i*1152+c]+float(pos[off+c])));
        }
        for(int j=0;j<27;j++){
            auto b="blocks."+std::to_string(j)+".";
            auto qkv=linear(norm(x,b+"norm1"),b+"attn.qkv",1152,3456);
            auto y=linear(attend(qkv),b+"attn.proj",1152,1152);
            for(int i=0;i<4608;i++) x[i]=float(BF(x[i]+y[i]));
            y=linear(norm(x,b+"norm2"),b+"mlp.linear_fc1",1152,4304);
            for(float &v:y) v=float(BF(.5f*v*(1.f+std::tanh(.7978845608028654f*v*(1.f+.044715f*v*v)))));
            y=linear(y,b+"mlp.linear_fc2",4304,1152);
            for(int i=0;i<4608;i++) x[i]=float(BF(x[i]+y[i]));
        }
        x=linear(norm(x,"merger.norm"),"merger.linear_fc1",4608,4608);
        for(float &v:x) v=float(BF(.5f*v*(1.f+std::erf(v*.7071067811865476f))));
        return linear(x,"merger.linear_fc2",4608,2048);
    }
};

static void encode_patches(Device &d,A100Vision &v,const float *patches,int h,int w) {
    int n=h*w;
    v.layout(n);
    check(cudaMemcpyAsync(v.output,patches,n*1536*sizeof(float),cudaMemcpyHostToDevice,d.stream));
    to_bf16<<<(n*1536+1023)/1024,256,0,d.stream>>>(v.output,v.work,n*1536);
    v.forward(d,1,h,w);
}

static void encode(Device &d,A100Vision &v,const uint8_t *rgb,int sh,int sw,int h,int w) {
    a100_vision::Frame frame{rgb,sh,sw};
    v.encode_rgb(d,&frame,1,h,w);
}

static void scrub_bounds(Device &d,A100Vision &v,const std::vector<uint8_t> &rgb) {
    constexpr size_t bytes=416ull*(4304*4+1152*4+4304*2+36*8);
    std::vector<unsigned char> data(bytes+256);
    check(cudaMemsetAsync(v.output,0x51,data.size(),d.stream));
    encode(d,v,rgb.data(),260,400,16,26);
    encode(d,v,rgb.data(),96,96,2,2);
    bool rejected=false;
    try {encode(d,v,rgb.data(),97,96,2,2);} catch(const std::invalid_argument&){rejected=true;}
    assert(rejected);
    v.scrub(d);
    check(cudaMemcpyAsync(data.data(),v.output,data.size(),cudaMemcpyDeviceToHost,d.stream));
    check(cudaStreamSynchronize(d.stream));
    assert(std::all_of(data.begin(),data.begin()+bytes,[](unsigned char c){return c==0;}));
    assert(std::all_of(data.begin()+bytes,data.end(),[](unsigned char c){return c==0x51;}));
    check(cudaMemsetAsync(v.output,0x17,1,d.stream));
    v.scrub(d);
    check(cudaStreamSynchronize(d.stream));
    unsigned char sentinel=0;
    check(cudaMemcpy(&sentinel,v.output,1,cudaMemcpyDeviceToHost));
    assert(sentinel==0x17);
}

static void rgb_model(Device &d,A100Vision &v,const std::vector<uint8_t> &rgb,int h,int w) {
    const int n=h*w;
    Vec x(n*1536),expected(n*512),got(n*512);
    for(int y=0;y<h*16;y++) for(int col=0;col<w*16;col++) for(int c=0;c<3;c++) {
        int p=(y/32*(w/2)+col/32)*4+(y/16%2)*2+(col/16%2);
        int j=p*1536+c*512+y%16*16+col%16;
        x[j]=x[j+256]=(rgb[(y*w*16+col)*3+c]/255.f-.5f)*2.f;
    }
    encode_patches(d,v,x.data(),h,w);
    check(cudaMemcpyAsync(expected.data(),v.output,expected.size()*4,cudaMemcpyDeviceToHost,d.stream));
    auto run=[&]{
        encode(d,v,rgb.data(),h*16,w*16,h,w);
        check(cudaStreamSynchronize(d.stream));
    };
    run();
    check(cudaMemcpy(got.data(),v.output,got.size()*4,cudaMemcpyDeviceToHost));
    assert(!memcmp(got.data(),expected.data(),got.size()*4));
    std::array<double,7> samples;
    for(double &ms:samples){
        auto start=std::chrono::steady_clock::now();
        run();
        ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count();
    }
    std::sort(samples.begin(),samples.end());
    printf("{\"patches\":%d,\"encode_rgb_p50_ms\":%.4f,\"max_ms\":%.4f}\n",n,samples[3],samples.back());
    fflush(stdout);
}

int main(int argc,char **argv){
    if(argc!=2) return 1;
    Device dev;
    check(cudaStreamCreateWithFlags(&dev.stream,cudaStreamNonBlocking));
    check(cublasCreate(&dev.handle));
    check(cublasSetStream(dev.handle,dev.stream));
    Reference cpu(dev,argv[1]);
    A100Vision encoder;
    auto *scratch=dev.alloc<float>(A100Vision::scratch_words+1);
    auto allocated=dev.total_bytes;
    encoder.init(dev,scratch);
    assert(encoder.output==scratch && allocated==dev.total_bytes);
    check(cudaMemsetAsync(scratch+A100Vision::scratch_words,0x77,4,dev.stream));
    std::vector<uint8_t> rgb(1024*1024*3);
    for(size_t i=0;i<rgb.size();i++) rgb[i]=uint8_t(i*29+i/17);
    scrub_bounds(dev,encoder,rgb);
#ifdef PERENCE_HOPPER
    verify_frames(dev,encoder);
#endif
    Vec x(4*1536),y(2048);
    for(size_t i=0;i<x.size();i++) x[i]=float(int((i*29+i/17)%255)-127)/127.f;
    encode_patches(dev,encoder,x.data(),2,2);
    check(cudaMemcpyAsync(y.data(),encoder.output,y.size()*4,cudaMemcpyDeviceToHost,dev.stream));
    check(cudaStreamSynchronize(dev.stream));
    auto expected=cpu.run(x);
    double norm=0,other=0,error=0,dot=0;
    for(int i=0;i<2048;i++){
        double a=expected[i],b=y[i];
        norm+=a*a; other+=b*b; error+=(a-b)*(a-b); dot+=a*b;
    }
    double cosine=dot/std::sqrt(norm*other),relative=std::sqrt(error/norm);
    printf("{\"vision_real_checkpoint_cosine\":%.9g,\"relative_l2\":%.9g}\n",cosine,relative);
    fflush(stdout);
    assert(cosine>0.999 && relative<.045);
    for(int h:{2,16,20,32,64}) rgb_model(dev,encoder,rgb,h,h);
    rgb_model(dev,encoder,rgb,16,26);
    encoder.scrub(dev);
    uint32_t guard;
    check(cudaMemcpyAsync(&guard,scratch+A100Vision::scratch_words,4,cudaMemcpyDeviceToHost,dev.stream));
    check(cudaMemcpyAsync(y.data(),encoder.output,y.size()*4,cudaMemcpyDeviceToHost,dev.stream));
    check(cudaStreamSynchronize(dev.stream));
    assert(guard==0x77777777);
    assert(std::all_of(y.begin(),y.end(),[](float a){return a==0.f;}));
}
