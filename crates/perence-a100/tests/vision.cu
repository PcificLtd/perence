#include "../kernels/vision.cuh"
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>

namespace v = a100_vision;

template<class T>
T *managed(size_t n) {
    T *p=nullptr;
    check(cudaMallocManaged(&p,sizeof(T)*n));
    return p;
}

static float round_bf(float x) {
    return float(BF(x));
}

static void close_value(float value,float expected,float tolerance) {
    if(!(std::abs(value-expected)<=tolerance)){
        fprintf(stderr,"vision discrepancy %.8f vs %.8f tolerance %.8f\n",value,expected,tolerance);
        std::exit(2);
    }
}

template<int Width>
__global__ void scalar_activation(const float *input,const BF *bias,BF *out,int n) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n) return;
    float x=float(BF(input[i]+float(bias[i%Width])));
    if constexpr(Width==4304) out[i]=.5f*x*(1.f+tanhf(.7978845608028654f*x*(1.f+.044715f*x*x)));
    else out[i]=.5f*x*(1.f+erff(x*.7071067811865476f));
}

template<int Width,int Rows>
static void activation() {
    constexpr int n=Width*Rows;
    auto *input=managed<float>(n);
    auto *bias=managed<BF>(Width);
    auto *expected=managed<BF>(n);
    auto *actual=managed<BF>(n+1);
    for(int i=0;i<n;i++){
        uint32_t bits=uint32_t(i%65536)<<16;
        float x;
        memcpy(&x,&bits,4);
        input[i]=std::isfinite(x)?x:0.f;
    }
    for(int pass=0;pass<2;pass++){
        for(int i=0;i<Width;i++) bias[i]=float(pass*((i*13)%177-85))/64.f;
        actual[n]=.25f;
        scalar_activation<Width><<<(n+255)/256,256>>>(input,bias,expected,n);
        v::activate<Width>(nullptr,input,bias,actual,n);
        check(cudaDeviceSynchronize());
        assert(memcmp(expected,actual,n*2)==0 && float(actual[n])==.25f);
    }
    cudaFree(input);cudaFree(bias);cudaFree(expected);cudaFree(actual);
}

static void projection() {
    Device d;
    check(cudaStreamCreateWithFlags(&d.stream,cudaStreamNonBlocking));
    check(cublasCreate(&d.handle));
    check(cublasSetStream(d.handle,d.stream));
    auto *x=d.alloc<BF>(4096*1152),*w=d.alloc<BF>(4304*1152),*bias=d.alloc<BF>(4304);
    auto *fp=d.alloc<float>(4096*4304);
    auto *out=d.alloc<BF>(4096*4304+1);
    std::mt19937 rng(615);
    std::normal_distribution<float> values;
    std::vector<BF> data(4304*1152);
    for(auto &b:data) b=values(rng);
    check(cudaMemcpy(x,data.data(),4096*1152*2,cudaMemcpyHostToDevice));
    check(cudaMemcpy(bias,data.data(),4304*2,cudaMemcpyHostToDevice));
    for(auto &b:data) b=values(rng)*.03125f;
    check(cudaMemcpy(w,data.data(),data.size()*2,cudaMemcpyHostToDevice));
    for(int n:{84,192,196,252,256,260,280,288,292,320,324,352,360,384,388,400,416,432,
               448,452,480,484,512,528,544,576,580,600,768,772,784,864,960,1024,1152,1536,2048,3072,4096}){
        int count=n*4304;
        std::vector<BF> got(count+1),expected(count+1);
        check(cudaMemsetAsync(out,0xff,(count+1)*2,d.stream));
        d.gemm_bf(x,w,fp,n,4304,1152);
        scalar_activation<4304><<<(count+255)/256,256,0,d.stream>>>(fp,bias,out,count);
        check(cudaMemcpyAsync(expected.data(),out,(count+1)*2,cudaMemcpyDeviceToHost,d.stream));
        check(cudaMemsetAsync(out,0xff,(count+1)*2,d.stream));
        v::expand(d,x,{w,bias},fp,out,n);
        check(cudaMemcpyAsync(got.data(),out,(count+1)*2,cudaMemcpyDeviceToHost,d.stream));
        check(cudaStreamSynchronize(d.stream));
        assert(!memcmp(got.data(),expected.data(),(count+1)*2));
    }
}

static void primitives() {
    constexpr int h=6,w=14,t=2,s=h*w,n=s*t,d=1152;
    auto *table=managed<BF>(2304*d);
    auto *offset=managed<BF>(3*d);
    auto *scale=managed<BF>(d);
    auto *x=managed<float>(v::max_patches*d);
    auto *angles=managed<float2>(v::max_patches*36);
    auto *res=managed<BF>(v::max_patches*d);
    auto *norm=managed<BF>(n*d);
    auto *qkv=managed<BF>(n*3*d);
    for(int j=0;j<2304*d;j++) table[j]=float(((j/d)/48)*3+(j/d)%48+(j%1152%5))/128.f;
    for(int j=0;j<3*d;j++) offset[j]=float(j%31-15)/64.f;
    for(int j=0;j<d;j++) scale[j]=float(j%7+1)/4.f;
    for(int j=0;j<v::max_patches*d;j++) x[j]=float((j*31+j/137)%211-105)/128.f;
    v::position<<<n,256>>>(x,table,offset,res,angles,h,w);
    check(cudaDeviceSynchronize());
    for(int i=0;i<n;i++){
        int py=(i%s/(w*2))*2+(i/2)%2, px=((i/4)%(w/2))*2+i%2;
        for(int j=0;j<36;j++){
            float angle=(j<18?py:px)*std::pow(10000.,-(j%18)/18.);
            close_value(angles[i*36+j].x,std::cos(angle),2e-6f);
            close_value(angles[i*36+j].y,std::sin(angle),2e-6f);
        }
        for(int col=0;col<d;col++){
            float pos=(py*47.f/(h-1)*3+px*47.f/(w-1)+col%5)/128.f;
            float expected=round_bf(round_bf(x[i*d+col]+float(offset[col]))+round_bf(pos));
            close_value(float(res[i*d+col]),expected,1e-6f);
        }
    }
    v::residual_norm<<<n,128>>>(res,x,offset,scale,offset,norm);
    check(cudaDeviceSynchronize());
    for(int i=0;i<n;i++){
        double m=0,ss=0;
        for(int j=0;j<d;j++) {
            float value=float(res[i*d+j]);
            m+=value;
            ss+=value*value;
        }
        m/=d;
        double inv=1./std::sqrt(ss/d-m*m+1e-6);
        for(int j=0;j<d;j++) {
            float expected=(float(res[i*d+j])-m)*inv*float(scale[j])+float(offset[j]);
            close_value(float(norm[i*d+j]),expected,0.004f*std::abs(expected)+1e-5f);
        }
    }
    v::rotate<<<n,288>>>(x,offset,angles,qkv);
    check(cudaDeviceSynchronize());
    for(int i=0;i<n;i++) for(int j=0;j<3*d;j++) {
        int z=i*3*d+j,p=(j%72)%36;
        float a=round_bf(x[z]+float(offset[j]));
        float b=round_bf(x[z+(j%72<36?36:-36)]+float(offset[j+(j%72<36?36:-36)]));
        float2 cs=angles[i*36+p];
        float expected=j>=2*d?a:a*cs.x+(j%72<36?-1:1)*b*cs.y;
        close_value(float(qkv[z]),expected,.004f*std::abs(expected)+1e-5f);
    }
    Device dev;
    check(cudaStreamCreateWithFlags(&dev.stream,cudaStreamNonBlocking));
    v::attention(dev,qkv,norm,t,s);
    check(cudaStreamSynchronize(dev.stream));
    double err=0,total=0;
    for(int row=0;row<n;row+=5) for(int head=0;head<16;head++) {
        double weights[s],sum=0;
        int begin=row/s*s;
        for(int j=0;j<s;j++){
            double score=0;
            for(int c=0;c<72;c++) {
                int off=head*72+c;
                score+=float(qkv[row*3*d+off])*float(qkv[(begin+j)*3*d+d+off]);
            }
            weights[j]=std::exp(score/std::sqrt(72.0)); sum+=weights[j];
        }
        for(int c=0;c<72;c++){
            double expected=0;
            for(int j=0;j<s;j++) expected+=float(qkv[(begin+j)*3*d+2*d+head*72+c])*(weights[j]/sum);
            float value=float(norm[row*d+head*72+c]);
            close_value(value,expected,0.006f);
            err+=(expected-value)*(expected-value);
            total+=expected*expected;
        }
    }
    assert(std::sqrt(err/total)<0.005);
    printf("{\"attention_relative_l2\":%.9g,\"frames\":%d,\"patches\":%d}\n",std::sqrt(err/total),t,n);
    v::position<<<4096,256>>>(x,table,offset,res,angles,2,2048);
    check(cudaDeviceSynchronize());
    for(int p=0;p<4096;p++) for(int j=0;j<18;j++) {
        double angle=(p/4*2+p%2)*std::pow(10000.,-j/18.);
        close_value(angles[p*36+18+j].x,std::cos(angle),2e-6f);
        close_value(angles[p*36+18+j].y,std::sin(angle),2e-6f);
    }
    cudaFree(table);cudaFree(offset);cudaFree(scale);cudaFree(x);cudaFree(angles);
    cudaFree(res);cudaFree(norm);cudaFree(qkv);
}

int main() {
    activation<4304,17>();
    activation<4304,385>();
    activation<4608,17>();
    activation<4608,385>();
    projection();
    primitives();
    puts("PASS vision patch order, interpolation, axial positions, normalization, rotary biases, bidirectional frame-local attention");
}
