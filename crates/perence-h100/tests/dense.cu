#include "check.cuh"
#include "../kernels/linear.cuh"
#include "../kernels/gate.cuh"

void verify(int m,int n,int k,bool exact=false) {
    Buffer<float> x(m*k),y(m*n),ws(n),xs(m);
    Buffer<int8_t> w(n*k),q(m*k);
    for(int r=0;r<m;r++)
        for(int j=0;j<k;j++) x[r*k+j]=r==2?0:exact?float(int(mix_bits(r*k+j)%29)-14):sample(unsigned(r*k+j)+31)*float(r%5+1);
    std::array<int8_t,65536> weights{};
    for(int i=0;i<65536;i++) weights[i]=exact?e4(float(i%15-7)):e4(360.f*(i-32768)*0x1p-15f);
    for(int c=0;c<n;c++) {
        ws[c]=float(1+c%7)*0.0005f;
        for(int j=0;j<k;j++) w[c*k+j]=weights[mix_bits(unsigned(c*k+j)+711)&65535];
    }
    check_cuda(hopper::quantize(nullptr,x.p,q.p,xs.p,m,k));
    check_cuda(hopper::linear_q(nullptr,q.p,xs.p,w.p,ws.p,y.p,m,n,k));
    check_cuda(cudaDeviceSynchronize());
    double signal=0,error=0,max_error=0;
    for(int r=0;r<m;r++) {
        float peak=0;
        for(int j=0;j<k;j++) peak=fmaxf(peak,fabsf(x[r*k+j]));
        const float s=peak==0.f?1.f:peak/448.f;
        near(xs[r],s,0,"scale",r,0);
        for(int j=0;j<k;j++) near(q[r*k+j],e4(x[r*k+j]*(1.f/s)),0,"encode",r,j);
        for(int c=0;c<n;c++) {
            if(n*m>65536 && c%73 && c!=n-1 && c!=0) continue;
            double sum=0,squares=0;
            for(int j=0;j<k;j++) {
                double v=double(decoded(q[r*k+j]))*decoded(w[c*k+j]);
                sum+=v;
                squares+=v*v;
            }
            const double want=sum*s*ws[c],diff=(y[r*n+c]-want);
            if(exact) near(y[r*n+c],float(sum)*(s*ws[c]),0,"exact projection",r,c);
            else near(y[r*n+c],want,0.0015*std::sqrt(squares)*s*ws[c],"projection",r,c);
            signal+=want*want;
            error+=diff*diff;
            max_error=std::max(max_error,std::abs(diff));
        }
    }
    printf("dense m=%d n=%d k=%d relative=%.9g max=%.9g\n",m,n,k,std::sqrt(error/signal),max_error);
    if(!(error<(exact?1.e-10:2.25e-8)*signal)) std::exit(1);
}

void independent(int n,int k) {
    Buffer<float> x(64*k),y(64*n),ref(64*n),ws(n),xs(64);
    Buffer<int8_t> w(n*k),q(64*k);
    for(int i=0;i<64*k;i++) x[i]=sample(i+821);
    for(int i=0;i<n*k;i++) w[i]=e4(sample(i+199)*312);
    for(int j=0;j<n;j++) ws[j]=float(1+j%3)*0.0005f;
    check_cuda(hopper::quantize(nullptr,x.p,q.p,xs.p,64,k));
    check_cuda(hopper::linear_q(nullptr,q.p,xs.p,w.p,ws.p,ref.p,64,n,k));
    for(int rows:{1,4,8,9,16,19,32,33,63}) {
        check_cuda(hopper::linear_q(nullptr,q.p,xs.p,w.p,ws.p,y.p,rows,n,k));
        check_cuda(cudaDeviceSynchronize());
        for(int i=0;i<rows*n;i++) near(y[i],ref[i],0,"cross-batch projection",rows,i);
    }
}

void tile_check(int m,int n,int k,bool wide=true) {
    int all=m*n;
    Buffer<int8_t> x(m*k),w(n*k);
    Buffer<float> xs(m),ws(n),base(all),result(all);
    for(int i=0;i<m*k;i++) x[i]=e4(sample(i+471)*301);
    for(int i=0;i<n*k;i++) w[i]=e4(sample(i+37)*208);
    for(int i=0;i<m;i++) xs[i]=float(1+i%9)*.0002f;
    for(int i=0;i<n;i++) ws[i]=float(1+i%7)*.0003f;
    if(hopper::wide_panel(m,n,k)!=wide) {
        std::fprintf(stderr,"Unexpected projection for %d %d %d\n",m,n,k);
        std::exit(1);
    }
    hopper::matrix_product<false><<<dim3((m+63)/64,n/64),128>>>(x.p,xs.p,w.p,ws.p,base.p,m,n,k);
    check_cuda(cudaGetLastError());
    check_cuda(hopper::linear_q(nullptr,x.p,xs.p,w.p,ws.p,result.p,m,n,k));
    check_cuda(cudaDeviceSynchronize());
    for(int i=0;i<all;i++) near(result[i],base[i],0,"tiled projection",i/n,i%n);
    printf("tile %d %d %d checked %d values\n",m,n,k,all);
}

void check_gate(int m) {
    Buffer<float> raw(m*4096),x(m*12288),tmp(m*4096),first(m),second(m);
    Buffer<BF> w(128);
    Buffer<int8_t> out(m*4096),reference(m*4096);
    for(int i=0;i<128;i++)w[i]=BF(sample(i+724));
    for(size_t i=0;i<raw.n;i++)raw[i]=i<4096?0:sample(i+87)*float(i%77);
    for(size_t i=0;i<x.n;i++)x[i]=sample(i+78)*float(i%124);
    delta_norm<<<dim3(8,m),128>>>(raw.p,x.p,w.p,tmp.p);
    check_cuda(hopper::quantize(nullptr,tmp.p,reference.p,first.p,m,4096));
    hopper::gate_quant<<<m,1024>>>(raw.p,x.p,w.p,out.p,second.p);
    check_cuda(cudaDeviceSynchronize());
    for(int i=0;i<m;i++)near(second[i],first[i],0,"gate scale",i,0);
    for(int i=0;i<m*4096;i++)near(out[i],reference[i],0,"gate value",i/4096,i%4096);
}

void replay(int n,int k) {
    Buffer<float> x(129*k),raw(129*4096),wide(129*12288),xs(129),ws(n),y(129*n),expected(129*n);
    Buffer<BF> norm(128);
    Buffer<int8_t> q(129*k),w(n*k);
    for(int i=0;i<n*k;i++) w[i]=e4(sample(i+34)*184.f);
    for(int j=0;j<n;j++) ws[j]=.01f*(j%4+1);
    for(int j=0;j<128;j++) norm[j]=BF(sample(j+14));
    for(size_t i=0;i<wide.n;i++) wide[i]=sample(i+3);
    cudaStream_t stream;
    check_cuda(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));
    for(int m:{1,4,8,9,16,17,32,33,48,49,64,129}) {
        auto pack=[&] {
            if(k==4096) hopper::gate_quant<<<m,1024,0,stream>>>(raw.p,wide.p,norm.p,q.p,xs.p);
            else check_cuda(hopper::quantize(stream,x.p,q.p,xs.p,m,k));
        };
        cudaGraph_t graph;
        cudaGraphExec_t plan;
        check_cuda(cudaStreamBeginCapture(stream,cudaStreamCaptureModeThreadLocal));
        pack();
        check_cuda(hopper::linear_q(stream,q.p,xs.p,w.p,ws.p,y.p,m,n,k));
        check_cuda(cudaStreamEndCapture(stream,&graph));
        check_cuda(cudaGraphInstantiate(&plan,graph,0));
        check_cuda(cudaGraphDestroy(graph));
        for(int i=0;i<3;i++) {
            auto *source=k==4096?raw.p:x.p;
            for(int j=0;j<m*k;j++) source[j]=sample(j+31*i+97*m);
            pack();
            hopper::matrix_product<false><<<dim3((m+63)/64,n/64),128,0,stream>>>(q.p,xs.p,w.p,ws.p,expected.p,m,n,k);
            check_cuda(cudaMemsetAsync(q.p,0xff,m*k,stream));
            check_cuda(cudaMemsetAsync(xs.p,0xff,m*sizeof(float),stream));
            check_cuda(cudaGraphLaunch(plan,stream));
            check_cuda(cudaStreamSynchronize(stream));
            for(int j=0;j<m*n;j++) near(y[j],expected[j],0,"replayed projection",j/n,j%n);
        }
        check_cuda(cudaGraphExecDestroy(plan));
    }
    check_cuda(cudaStreamDestroy(stream));
}

int main() {
    for(int m:{1,8,39,128,769})check_gate(m);
    cudaDeviceProp props;
    check_cuda(cudaGetDeviceProperties(&props,0));
    printf("device=%s capability=%d.%d sm=%d memory=%zu l2=%d\n",props.name,props.major,props.minor,
           props.multiProcessorCount,props.totalGlobalMem,props.l2CacheSize);
    if(props.major!=9 || props.minor || props.multiProcessorCount!=132) return 2;
    if(hopper::wide_panel(256,2048,4096) || hopper::wide_panel(31,12288,2048)
       || hopper::wide_panel(1024,9216,256) || hopper::wide_panel(1024,12280,2048)) return 1;
    tile_check(885,12288,2048);
    tile_check(2049,9216,2048);
    tile_check(512,9216,2048);
    tile_check(1537,2048,4096);
    tile_check(2048,2048,4096);
    tile_check(1024,12288,2048);
    int small=0,panel=0;
    check_cuda(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&small,hopper::matrix_product<false>,128,0));
    check_cuda(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&panel,hopper::project_panel,128,
        hopper::panel_bytes*hopper::panel_depth));
    if(small!=4 || panel!=3) return 3;
    for(int m:{17,24,32,33,48,49,64,65,97,128,129,191,257,288,289,321,384,385})
        tile_check(m,2048,m%2?4096:2048,false);
    for(int m:{33,48,49,64,65})
        tile_check(m,m%2?9216:12288,2048,false);
    independent(136,512);
    tile_check(11,64,1024,false);
    tile_check(3,256,1536,false);
    independent(2048,2048);
    independent(2048,4096);
    independent(9216,2048);
    independent(12288,2048);
    replay(2048,2048);
    replay(2048,4096);
    replay(9216,2048);
    replay(12288,2048);
    for(int m:{1,2,3,4,7,8,9,16,23,31,32,33,63,64,65,127,128,129,256})
        verify(m,136,512);
    for(int m:{1,8,16,32,33}) verify(m,136,512,true);
    verify(128,128,2048,true);
    verify(1,12288,2048);
    verify(8,2048,4096);
    verify(16,2048,4096);
    verify(7,2048,2048);
    verify(9,2048,2048);
    verify(11,64,2048,true);
    verify(3,128,2048,true);
    verify(19,128,2048);
    verify(129,128,2048);
    verify(513,256,2048);
    return 0;
}
