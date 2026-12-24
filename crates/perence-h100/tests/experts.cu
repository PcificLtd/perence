#include "check.cuh"
#include "../kernels/experts.cuh"

constexpr int width=512,hidden=2048,active=11,shared=active;
constexpr size_t first=2*width*hidden,second=hidden*width;

template<class T>
void integers(Buffer<T> &buf,unsigned seed) {
    int8_t values[16];
    for(int j=0;j<16;j++) values[j]=e4(float(j-8));
    for(size_t i=0;i<buf.n;i++) buf[i]=values[mix_bits(i+seed)%16];
}

int main() {
    constexpr int max_m=8192;
    using hopper::experts::bytes;
    using hopper::experts::capacity;
    using hopper::experts::tile_height;
    if(tile_height(max_m)<=64 || tile_height(2048)>64 || bytes(0) || bytes(max_m+1))return 5;
    if(tile_height(112)!=8 || tile_height(113)!=16 || tile_height(192)!=16 ||
       tile_height(193)!=32 || tile_height(991)!=32 || tile_height(992)!=48 ||
       tile_height(1535)!=48 || tile_height(1536)!=64) return 7;
    for(int m=1;m<=max_m;m++) {
        int rows=tile_height(m);
        int levels=std::min(8*m,256);
        if(rows%8 || bytes(m)<=bytes(m-1) || capacity(m)!=levels+(8*m-levels)/rows)return 6;
    }
    Buffer<int8_t> w((active+1)*first),u((active+1)*second),x(hidden*max_m);
    Buffer<float> gs(2*width*(active+1)),ds(hidden*(active+1)),xs(max_m);
    Buffer<int> ids(8*max_m);
    Buffer<float> scores(8*max_m),gate(max_m),y(hidden*max_m);
    integers(w,77);
    integers(u,272);
    integers(x,81);
    for(int j=0;j<(active+1)*2*width;j++) gs[j]=(1+j%3)*0x1p-8f;
    for(int j=0;j<(active+1)*hidden;j++) ds[j]=(1+j%7)*0x1p-7f;
    for(int i=0;i<max_m;i++) {
        xs[i]=(1+i%5)*0x1p-4f;
        gate[i]=sample(i);
        for(int r=0;r<8;r++) {
            ids[i*8+r]=(i*7+r*3)%active;
            scores[i*8+r]=(r+1)/36.f;
        }
    }
    for(int m:{1,2,3,4,7,8,9,21,33,63,64,112,113,117,127,128,192,193,251,512,991,992,1024,1025,1535,1536,1811,2048,6143,6144,7168,7679,7680,8191,8192}) {
        Buffer<unsigned char> temp(hopper::experts::bytes(m)+256);
        check_cuda(cudaMemset(temp.p,0xcd,temp.n));
        check_cuda(cudaMemset(y.p,0xff,sizeof(float)*hidden*m));
        auto compute=[&](cudaStream_t stream) {
            check_cuda(hopper::experts::execute(stream,x.p,xs.p,{ids.p},scores.p,w.p,gs.p,u.p,ds.p,y.p,m,temp.p,
                w.p+first*active,gs.p+2*width*active,u.p+second*active,ds.p+hidden*active,gate.p,nullptr));
        };
        compute(nullptr);
        check_cuda(cudaDeviceSynchronize());
        if(m==1 || m==8 || m==112 || m==113 || m==192) {
            cudaStream_t stream;
            cudaGraph_t graph;
            cudaGraphExec_t plan;
            check_cuda(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));
            check_cuda(cudaStreamBeginCapture(stream,cudaStreamCaptureModeThreadLocal));
            compute(stream);
            check_cuda(cudaStreamEndCapture(stream,&graph));
            check_cuda(cudaGraphInstantiate(&plan,graph,0));
            check_cuda(cudaGraphDestroy(graph));
            for(int run=0;run<3;run++) {
                for(int j=0;j<m*8;j++) ids[j]=(ids[j]+run+1)%active;
                compute(stream);
                check_cuda(cudaStreamSynchronize(stream));
                std::vector<float> want(y.p,y.p+m*hidden);
                check_cuda(cudaMemsetAsync(temp.p,0xcd,temp.n,stream));
                check_cuda(cudaMemsetAsync(y.p,0xff,sizeof(float)*m*hidden,stream));
                check_cuda(cudaGraphLaunch(plan,stream));
                check_cuda(cudaStreamSynchronize(stream));
                for(int j=0;j<m*hidden;j++) near(y[j],want[j],0,"expert replay",j/hidden,j%hidden);
            }
            check_cuda(cudaGraphExecDestroy(plan));
            check_cuda(cudaStreamDestroy(stream));
        }
        for(size_t j=temp.n-256;j<temp.n;j++) if(temp[j]!=0xcd) return 2;
        for(int j=0;j<m*hidden;j++) if(!std::isfinite(y[j])) return 3;
        auto ws=hopper::experts::layout(temp.p,m);
        std::vector<int> location(8*m,-1);
        for(int i=0;i<m*8;i++) {
            int slot=ws.sorted[i];
            if(slot<0 || slot>=m*8 || location[slot]!=-1) return 5;
            if(i && ids[ws.sorted[i-1]]>ids[slot]) return 6;
            location[slot]=i;
        }
        for(int row:{0,m/2,m-1}) {
            float out[hidden]={};
            double norm[hidden]={};
            for(int route=0;route<9;route++) {
                int slot=row*8+route;
                int id=route==8?shared:ids[slot];
                float a[width],b[width],peak=0;
                for(int j=0;j<width;j++) {
                    int g=0,v=0;
                    int base=id*2*width+j;
                    for(int p=0;p<hidden;p++) {
                        int t=int(decoded(x[row*hidden+p]));
                        g+=int(decoded(w[base*hidden+p]))*t;
                        v+=int(decoded(w[(base+width)*hidden+p]))*t;
                    }
                    float z=float(g)*gs[base]*xs[row];
                    a[j]=(z/(1.f+std::exp(-z)))*(float(v)*gs[base+width]*xs[row]);
                    peak=std::max(peak,std::abs(a[j]));
                }
                float scale=peak==0?1:peak/448.f;
                for(int j=0;j<width;j++) b[j]=decoded(e4(a[j]*(1.f/scale)));
                int index=route==8?m*8+row:slot;
                int packed=route==8?index:location[index];
                near(ws.hs[packed],scale,std::abs(scale)*2e-6,"expert scale",index,0);
                for(int j=0;j<width;j++)
                    near(decoded(ws.hq[packed*width+j]),b[j],0,"expert quantization",index,j);
                float s=route==8?1.f/(1.f+std::exp(-gate[row])):scores[slot];
                for(int col=0;col<hidden;col+=19) {
                    double t=0,squares=0;
                    for(int j=0;j<width;j++) {
                        double prod=double(decoded(u[(id*hidden+col)*width+j]))*b[j];
                        t+=prod;
                        squares+=prod*prod;
                    }
                    double scale_out=ds[id*hidden+col]*scale;
                    norm[col]+=squares*scale_out*scale_out*s*s;
                    near(ws.terms[index*hidden+col],t*scale_out,0.0015*std::sqrt(squares)*scale_out,"down",index,col);
                    out[col]+=float(t)*ds[id*hidden+col]*scale*s;
                }
            }
            double err=0,signal=0;
            for(int col=0;col<hidden;col+=19) {
                near(y[row*hidden+col],out[col],0.0015*std::sqrt(norm[col]),"combined expert",row,col);
                double diff=double(y[row*hidden+col])-out[col];
                signal+=double(out[col])*out[col];
                err+=diff*diff;
            }
            printf("check m=%d row=%d relative=%g\n",m,row,std::sqrt(err/signal));
            if(!(err<4e-8*signal)) return 4;
        }
        printf("grouped experts m=%d workspace=%zu\n",m,temp.n-256);
    }
    return 0;
}
