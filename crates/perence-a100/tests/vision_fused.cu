#include "../kernels/vision.cuh"
#include <array>
#include <cmath>
#include <cassert>
#include <random>
#include <cstdio>

constexpr int score_count=16*512*512;

__global__ void softmax(const float *scores,BF *probs,int n) {
    int t=threadIdx.x;
    scores+=blockIdx.x*n;
    probs+=blockIdx.x*n;
    __shared__ float temp[8];
    float peak=-CUDART_INF_F;
    for(int i=t;i<n;i+=256) peak=fmaxf(peak,scores[i]);
    #pragma unroll
    for(int step=16;step;step/=2) peak=fmaxf(peak,__shfl_xor_sync(0xffffffff,peak,step));
    if(!(t%32)) temp[t/32]=peak;
    __syncthreads();
    peak=temp[t%8];
    #pragma unroll
    for(int step=4;step;step/=2) peak=fmaxf(peak,__shfl_xor_sync(0xffffffff,peak,step));
    __syncthreads();
    float z=0.f;
    for(int i=t;i<n;i+=256) z+=expf(scores[i]-peak);
    float inv=1.f/block_total(z,temp);
    for(int i=t;i<n;i+=256) probs[i]=expf(scores[i]-peak)*inv;
}

static void baseline(Device &d,const BF *qkv,BF *out,int t,int n,float *scores,BF *prob) {
    const float scale=1.f/std::sqrt(72.f),one=1.f,zero=0.f;
    int chunk=score_count/(16*n);
    for(int f=0;f<t;f++) for(int p=0;p<n;p+=chunk) {
        int m=std::min(n-p,chunk);
        const BF *frame=qkv+f*n*3456;
        check(cublasGemmStridedBatchedEx(d.handle,CUBLAS_OP_T,CUBLAS_OP_N,n,m,72,&scale,
            frame+1152,CUDA_R_16BF,3456,72,frame+p*3456,CUDA_R_16BF,3456,72,
            &zero,scores,CUDA_R_32F,n,n*m,16,CUBLAS_COMPUTE_32F,CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        softmax<<<16*m,256,0,d.stream>>>(scores,prob,n);
        check(cublasGemmStridedBatchedEx(d.handle,CUBLAS_OP_N,CUBLAS_OP_N,72,m,n,&one,
            frame+2304,CUDA_R_16BF,3456,72,prob,CUDA_R_16BF,n,n*m,
            &zero,out+(f*n+p)*1152,CUDA_R_16BF,1152,72,16,CUBLAS_COMPUTE_32F,CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    }
}

static double measure(Device &d,const BF *qkv,BF *output,int n,int t,bool fused,float *scores,BF *prob) {
    auto call=[&]{
        if(fused) a100_vision::attention(d,qkv,output,t,n);
        else baseline(d,qkv,output,t,n,scores,prob);
    };
    call();
    check(cudaStreamSynchronize(d.stream));
    cudaEvent_t begin,end;
    check(cudaEventCreate(&begin)); check(cudaEventCreate(&end));
    std::array<float,11> times{};
    int reps=std::max(1,4096/n);
    for(auto &us:times){
        check(cudaEventRecord(begin,d.stream));
        for(int i=0;i<reps;i++) call();
        check(cudaEventRecord(end,d.stream));
        check(cudaEventSynchronize(end));
        check(cudaEventElapsedTime(&us,begin,end));
        us*=1000.f/reps;
    }
    check(cudaEventDestroy(begin)); check(cudaEventDestroy(end));
    std::sort(times.begin(),times.end());
    return times[5];
}

int main(){
    Device d;
    check(cudaStreamCreateWithFlags(&d.stream,cudaStreamNonBlocking));
    check(cublasCreate(&d.handle));
    check(cublasSetStream(d.handle,d.stream));
    auto scores=d.alloc<float>(score_count);
    auto prob=d.alloc<BF>(score_count);
    auto qkv=d.alloc<BF>(4096*3456);
    auto out=d.alloc<BF>(4096*1152);
    std::vector<BF> input(4096*3456);
    std::mt19937 generator(59827);
    std::normal_distribution<float> values;
    for(auto &v:input) v=values(generator);
    check(cudaMemcpy(qkv,input.data(),input.size()*2,cudaMemcpyHostToDevice));
    for(int n:{4,84,256,384,576,1024,2048,4096}){
        int t=n==84?2:1;
        std::vector<BF> ref(t*n*1152),y(ref.size());
        double before=measure(d,qkv,out,n,t,false,scores,prob);
        check(cudaMemcpy(ref.data(),out,ref.size()*2,cudaMemcpyDeviceToHost));
        check(cudaMemset(out,0xff,ref.size()*2));
        double after=measure(d,qkv,out,n,t,true,scores,prob);
        check(cudaMemcpy(y.data(),out,y.size()*2,cudaMemcpyDeviceToHost));
        double sum=0,err=0,peak=0;
        for(size_t i=0;i<ref.size();i++){
            double a=float(ref[i]),b=float(y[i]);
            sum+=a*a;
            err+=(a-b)*(a-b);
            peak=std::max(peak,std::abs(a-b));
        }
        printf("{\"n\":%d,\"t\":%d,\"baseline_us\":%.4f,\"fused_us\":%.4f,\"relative_l2\":%.8g,\"peak\":%.8g}\n",
                n,t,before,after,std::sqrt(err/sum),peak);
        fflush(stdout);
        assert(std::sqrt(err/sum)<.006 && peak<=.03125);
    }
}
