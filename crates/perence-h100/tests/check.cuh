#pragma once
#include <cuda_runtime.h>
#include <cuda_fp8.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

inline void check_cuda(cudaError_t status) {
    if(status!=cudaSuccess) {
        std::fprintf(stderr,"%s\n",cudaGetErrorString(status));
        std::exit(2);
    }
}

template<class T>
struct Buffer {
    T *p;
    size_t n;
    explicit Buffer(size_t count):n(count) {
        check_cuda(cudaMallocManaged(&p,n*sizeof(T)));
    }
    ~Buffer() {cudaFree(p);}
    Buffer(const Buffer&)=delete;
    Buffer& operator=(const Buffer&)=delete;
    T& operator[](size_t i) {return p[i];}
};

inline int8_t e4(float x) {
    return static_cast<int8_t>(__nv_fp8_e4m3(x).__x);
}

inline float decoded(int8_t raw) {
    static const auto table=[] {
        std::array<float,256> values{};
        for(int i=0;i<256;i++) {
            __nv_fp8_e4m3 x;
            x.__x=static_cast<unsigned char>(i);
            values[i]=float(x);
        }
        return values;
    }();
    return table[static_cast<unsigned char>(raw)];
}

inline unsigned mix_bits(unsigned v) {
    v^=v>>16;
    v*=0x7feb352d;
    v^=v>>15;
    v*=0x846ca68b;
    return v^(v>>16);
}

inline float sample(unsigned i) {
    return (int(mix_bits(i)&0xffff)-32768)*0x1p-15f;
}

inline void near(float got,double want,double tolerance,const char *what,int row,int col) {
    if(!(std::abs(got-want)<=tolerance)) {
        std::fprintf(stderr,"%s [%d,%d] actual=%g expected=%g tolerance=%g\n",what,row,col,got,want,tolerance);
        std::exit(1);
    }
}
