#include "check.cuh"
#include <cuda_bf16.h>
#include "../kernels/prompt.cuh"

using BF=__nv_bfloat16;
struct Layers {const BF *p[5];};

float value(unsigned i,unsigned seed) {
    return float(int(mix_bits(i+seed)%41)-20)*.125f;
}

void verify(int m) {
    constexpr int patterns=32,k=2048,n=512;
    Buffer<BF> x(m*k),w(5*n*k);
    Buffer<float> y(5*m*n);
    Layers layers{};
    for(int i=0;i<m*k;i++) x[i]=value(i%(patterns*k),401);
    for(int i=0;i<5*n*k;i++) w[i]=value(i%(patterns*k),107+i/(n*k));
    for(int j=0;j<5;j++) layers.p[j]=w.p+j*n*k;
    check_cuda(cudaMemset(y.p,0xff,y.n*sizeof(float)));
    hopper::map_history(nullptr,x.p,layers,y.p,m);
    check_cuda(cudaDeviceSynchronize());
    for(int j=0;j<5;j++) {
        float expected[patterns][patterns]{};
        for(int a=0;a<patterns;a++)
            for(int b=0;b<patterns;b++)
                for(int i=0;i<k;i++) expected[a][b]+=value(a*k+i,401)*value(b*k+i,107+j);
        for(int r=0;r<m;r++) for(int c=0;c<n;c++) {
            float v=y[(j*m+r)*n+c];
            if(v!=expected[r%patterns][c%patterns]) {
                std::fprintf(stderr,"Draft mismatch %d %d %d %d %.9g\n",m,j,r,c,v);
                std::exit(1);
            }
        }
    }
    std::printf("Verified 5 x %d x 512\n",m);
}

int main() {
    for(int m:{33,63,64,65,128,257,639,704,767,768,831,832})verify(m);
}
