#include "../kernels/delta.cuh"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

static void checked(cudaError_t code, int line) {
    if (code != cudaSuccess) {
        std::fprintf(stderr, "CUDA line %d: %s\n", line, cudaGetErrorString(code));
        std::exit(2);
    }
}

#define GPU(call) checked(call, __LINE__)

template<class T>
struct Array {
    T *p;
    size_t n;
    explicit Array(size_t n) : n(n) { GPU(cudaMalloc(&p, n * sizeof(T))); }
    ~Array() { GPU(cudaFree(p)); }
    void upload(const T *from) { GPU(cudaMemcpy(p, from, n * sizeof(T), cudaMemcpyHostToDevice)); }
    void read(T *to) const { GPU(cudaMemcpy(to, p, n * sizeof(T), cudaMemcpyDeviceToHost)); }
};

static float noise(unsigned i) {
    i = (i ^ (i >> 16)) * 0x7feb352du;
    i = (i ^ (i >> 15)) * 0x846ca68bu;
    i ^= i >> 16;
    return float(int(i & 65535)-32768) / 32768.f;
}

struct Difference {
    double peak = 0, sq = 0, norm = 0;
    void add(double y, double ref) {
        if (!std::isfinite(ref) || !std::isfinite(y)) {
            std::fprintf(stderr,"invalid difference candidate=%g reference=%g\n",y,ref);
            std::exit(3);
        }
        double d = y - ref;
        peak = std::max(peak, std::abs(d));
        sq += d * d;
        norm += ref * ref;
    }
    double relative() const { return std::sqrt(sq / std::max(1.e-32, norm)); }
};

constexpr int state_words = 32 * 128 * 128;

struct Trial {
    int batch, len, m, slots;
    size_t ws;
    std::vector<Row> rows;
    std::vector<float> x, ab, h, out, ref, base_state, final_state;
    std::array<BF, 32> decay, bias;
    Array<Row> drows;
    Array<float> dx, dab, dstate, dy;
    Array<BF> da, db;
    Array<unsigned char> workspace;
    cudaStream_t stream;

    Trial(int batch, int len) : batch(batch), len(len), m(batch*len), slots(batch+1),
        ws(delta_bytes(m)),
        rows(m), x(m*8192), ab(m*64), h(slots*state_words), out(m*4096), ref(out.size()),
        base_state(h.size()), final_state(h.size()),
        drows(m), dx(x.size()), dab(ab.size()), dstate(std::max(size_t(slots*state_words), size_t(32*state_words))),
        dy(out.size()), da(32), db(32), workspace(ws+256) {
        GPU(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
        for (int i=0;i<m;++i) {
            rows[i] = {};
            rows[i].slot = batch-i/len;
            rows[i].pos = 30000+i%len;
        }
        for (int i=0;i<32;++i) {
            decay[i] = BF(-3.0f+float(i%8)*.75f);
            bias[i] = BF(-.5f*float(i%7));
        }
        decay[0]=BF(-16.f);
        for (size_t i=0;i<x.size();++i) {
            float z=noise(i+7)*2.f;
            x[i]=z/(1.f+std::exp(-z));
        }
        for (size_t i=0;i<ab.size();++i) ab[i] = 4.f*noise(i+149);
        for (int t=0;t<m;t++) {
            if (t%23 == 2) std::fill_n(x.data()+8192*t+2048+128*3,128,0.f);
            if (t%29 == 3) std::fill_n(x.data()+8192*t+128*11,128,0.f);
            if (t%17 == 5) ab[64*t+9] = 95.f;
            if (t%19 == 7) ab[64*t+17] = -100.f;
            if (t%37 == 11) ab[64*t+31] = 95.f;
            if (t%41 == 13) ab[64*t+43] = -100.f;
            if (t%43 == 14) ab[64*t+48] = 100.f;
        }
        for(size_t i=0;i<h.size();++i) h[i]=.05f*noise(i+361);
        drows.upload(rows.data()); dx.upload(x.data()); dab.upload(ab.data()); da.upload(decay.data()); db.upload(bias.data());
        GPU(cudaMemset(dstate.p,0,dstate.n*4));
        GPU(cudaMemset(workspace.p,0xb7,workspace.n));
        GPU(cudaStreamSynchronize(nullptr));
    }

    ~Trial() { GPU(cudaStreamDestroy(stream)); }

    void launch(int optimized, int slot_offset=0) {
        float *state = dstate.p+size_t(slot_offset)*state_words;
        if(optimized==2){
            a100_delta::prepare(stream,batch,len,dx.p,dab.p,da.p,db.p,workspace.p);
            return;
        }
        if(optimized==3){
            a100_delta::recur(stream,drows.p,batch,len,dx.p,state,dy.p,workspace.p);
            return;
        }
        if (optimized) {
            fast_delta(stream,drows.p,batch,len,dx.p,dab.p,da.p,db.p,state,dy.p,workspace.p);
            return;
        }
        launch_delta(stream,drows.p,batch,len,dx.p,dab.p,da.p,db.p,state,dy.p);
    }

    void run(bool optimized, std::vector<float>& y,std::vector<float>& state) {
        GPU(cudaMemcpyAsync(dstate.p,h.data(),h.size()*4,cudaMemcpyHostToDevice,stream));
        GPU(cudaMemsetAsync(dy.p,0xff,dy.n*4,stream));
        launch(optimized);
        GPU(cudaGetLastError());
        GPU(cudaStreamSynchronize(stream));
        dy.read(y.data());
        GPU(cudaMemcpy(state.data(),dstate.p,h.size()*4,cudaMemcpyDeviceToHost));
        if(std::memcmp(h.data(),state.data(),state_words*4)) std::exit(4);
        unsigned char guard[256];
        GPU(cudaMemcpy(guard,workspace.p+ws,sizeof(guard),cudaMemcpyDeviceToHost));
        for(auto byte:guard) if(byte!=0xb7) std::exit(5);
    }

    void cpu(Difference &dy_cpu,Difference &dh_cpu) {
        for (int b : {0,batch-1}) for (int head : {0,1,6,9,13,17,22,31}) for (int val : {0,55,127}) {
            int start=((rows[b*len].slot*32+head)*128+val)*128;
            double state[128];
            std::copy_n(h.data()+start,128,state);
            double scale=-std::exp(double(float(decay[head])));
            for (int t=b*len;t<(b+1)*len;++t) {
                const float *q=x.data()+8192*t+(head/2)*128, *k=q+2048;
                double v=x[t*8192+4096+head*128+val];
                double a=ab[t*64+head]+double(float(bias[head]));
                double g=std::exp(scale*std::log1p(std::exp(a)));
                double beta=1./(1.+std::exp(-double(ab[t*64+32+head])));
                double qq=1.e-6,kk=1.e-6,p=0.;
                for(int j=0;j<128;++j) {
                    qq+=double(q[j])*q[j];
                    kk+=double(k[j])*k[j];
                    p+=state[j]*k[j];
                }
                double err=(v-g*p/std::sqrt(kk))*beta;
                double y=0.;
                for(int j=0;j<128;++j) {
                    state[j]=state[j]*g+err*k[j]/std::sqrt(kk);
                    y+=state[j]*q[j];
                }
                dy_cpu.add(ref[t*4096+head*128+val],y/std::sqrt(128.*qq));
            }
            for(int j=0;j<128;++j) dh_cpu.add(base_state[start+j],state[j]);
        }
    }

    template<class F>
    double measure(F fn,int copies) {
        cudaGraph_t graph;
        cudaGraphExec_t exec;
        cudaEvent_t a,b;
        GPU(cudaEventCreate(&a));GPU(cudaEventCreate(&b));
        GPU(cudaStreamBeginCapture(stream,cudaStreamCaptureModeGlobal));
        for(int c=0;c<copies;++c) fn(c*batch);
        GPU(cudaStreamEndCapture(stream,&graph));
        GPU(cudaGraphInstantiate(&exec, graph,0));
        GPU(cudaGraphLaunch(exec,stream));
        GPU(cudaStreamSynchronize(stream));
        std::array<double,9> times;
        int loops=std::clamp(1024/(m*copies),1,16);
        for(auto &us:times) {
            GPU(cudaEventRecord(a,stream));
            for(int j=0;j<loops;++j) GPU(cudaGraphLaunch(exec,stream));
            GPU(cudaEventRecord(b,stream)); GPU(cudaEventSynchronize(b));
            float ms;
            GPU(cudaEventElapsedTime(&ms,a,b));
            us=double(ms)*1000./(loops*copies);
        }
        GPU(cudaEventDestroy(a));GPU(cudaEventDestroy(b));
        GPU(cudaGraphExecDestroy(exec));GPU(cudaGraphDestroy(graph));
        std::sort(times.begin(),times.end());
        return times[4];
    }

    double time(int optimized,int copies) {
        return measure([&](int offset){launch(optimized,offset);},copies);
    }

    void combined(const float *raw,const BF *filter,size_t words) {
        Array<float> history(words);
        auto reset=[&](){
            GPU(cudaMemcpyAsync(history.p,h.data(),words*4,cudaMemcpyHostToDevice,stream));
            GPU(cudaMemcpyAsync(dstate.p,h.data(),h.size()*4,cudaMemcpyHostToDevice,stream));
            GPU(cudaMemsetAsync(dx.p,0xff,dx.n*4,stream));
            GPU(cudaMemsetAsync(dy.p,0xff,dy.n*4,stream));
        };
        auto base=[&](int) {
            fast_conv(stream,drows.p,batch,len,raw,filter,history.p,dx.p);
            fast_delta(stream,drows.p,batch,len,dx.p,dab.p,da.p,db.p,dstate.p,dy.p,workspace.p);
        };
        auto fused=[&](int start,int width) {
            fast_gdn(stream,drows.p+start,batch,width,raw+12288*start,filter,history.p,dx.p,
                     dab.p+64*start,da.p,db.p,dstate.p,dy.p+4096*start,workspace.p);
        };
        reset();
        base(0);
        GPU(cudaStreamSynchronize(stream));
        dy.read(ref.data());
        GPU(cudaMemcpy(base_state.data(),dstate.p,h.size()*4,cudaMemcpyDeviceToHost));
        std::vector<float> previous(words),saved(words);
        history.read(previous.data());
        auto verify=[&](int cut){
            GPU(cudaGetLastError());
            GPU(cudaStreamSynchronize(stream));
            if(!cut && len>=512 && batch==1) {
                unsigned sentinel;
                GPU(cudaMemcpy(&sentinel,dx.p,4,cudaMemcpyDeviceToHost));
                if(sentinel!=0xffffffffu) {
                    std::fprintf(stderr,"unnecessary query write at len=%d\n",len);
                    std::exit(16);
                }
            }
            history.read(saved.data());
            dy.read(out.data());
            GPU(cudaMemcpy(final_state.data(),dstate.p,h.size()*4,cudaMemcpyDeviceToHost));
            if(std::memcmp(out.data(),ref.data(),dy.n*4) || std::memcmp(previous.data(),saved.data(),words*4)
                    || std::memcmp(base_state.data(),final_state.data(),h.size()*4)) {
                std::fprintf(stderr,"combined mismatch batch=%d len=%d cut=%d\n",batch,len,cut);
                std::exit(11);
            }
        };
        reset();
        fused(0,len);
        verify(0);
        if(batch==1 && len>16) {
            int cut=std::min(2048,((len/2+15)/16)*16);
            reset();
            fused(0,cut);
            fused(cut,len-cut);
            verify(cut);
        }
        if(len>=16) {
            double before=measure(base,1);
            double after=measure([&](int){fused(0,len);},1);
            double again=measure(base,1);
            std::printf(",\"previous_us\":%.3f,\"combined_us\":%.3f,\"previous_repeat_us\":%.3f",before,after,again);
        }
    }

    void convolution(int copies) {
        Array<float> raw(m*12288);
        Array<BF> filter(8192*4);
        x.resize(raw.n);
        for(size_t i=0;i<x.size();i++) x[i]=noise(i+77);
        raw.upload(x.data());
        std::vector<BF> f(filter.n);
        for(size_t i=0;i<f.size();i++) f[i]=BF(noise(i+1117));
        filter.upload(f.data());
        GPU(cudaStreamSynchronize(nullptr));
        size_t words=slots*3*8192;
        auto run_conv=[&](bool optimized,int offset) {
            float *state=dstate.p+size_t(offset)*3*8192;
            if(optimized) fast_conv(stream,drows.p,batch,len,raw.p,filter.p,state,dx.p);
            else launch_conv(stream,drows.p,batch,len,raw.p,filter.p,state,dx.p);
        };
        for(bool opt:{false,true}) {
            GPU(cudaMemcpyAsync(dstate.p,h.data(),words*4,cudaMemcpyHostToDevice,stream));
            GPU(cudaMemsetAsync(dx.p,0xff,dx.n*4,stream));
            run_conv(opt,0);
            GPU(cudaStreamSynchronize(stream));
            auto &state=opt?final_state:base_state;
            GPU(cudaMemcpy(state.data(),dstate.p,words*4,cudaMemcpyDeviceToHost));
            auto &y=opt?out:ref;
            y.resize(dx.n);
            dx.read(y.data());
        }
        if(ref!=out || !std::equal(h.begin(),h.begin()+3*8192,final_state.begin())
                || !std::equal(base_state.begin(),base_state.begin()+words,final_state.begin())) {
            std::puts(",\"conv_exact\":false}");
            std::exit(10);
        }
        double b=measure([&](int offset){run_conv(false,offset);},copies);
        double a=measure([&](int offset){run_conv(true,offset);},copies);
        combined(raw.p,filter.p,words);
        std::printf(",\"conv_exact\":true,\"conv_base_us\":%.3f,\"conv_fast_us\":%.3f",b,a);
    }

    void replay() {
        if(batch!=1 || len<2 || len==16) return;
        GPU(cudaMemcpyAsync(dstate.p,h.data(),h.size()*4,cudaMemcpyHostToDevice,stream));
        GPU(cudaMemsetAsync(dy.p,0xff,dy.n*4,stream));
        for(int i=0;i<len;) {
            int n=len<16?1:i?len-i:16;
            fast_delta(stream,drows.p+i,1,n,dx.p+8192*i,dab.p+64*i,da.p,db.p,dstate.p,dy.p+i*4096,workspace.p);
            i+=n;
        }
        GPU(cudaStreamSynchronize(stream));
        std::vector<float> one(out.size()),state(h.size());
        dy.read(one.data());
        GPU(cudaMemcpy(state.data(),dstate.p,h.size()*4,cudaMemcpyDeviceToHost));
        if(one!=out || state!=final_state) {
            std::fprintf(stderr,"inconsistent replay batch=%d len=%d\n",batch,len);
            std::exit(7);
        }
    }

    static double unpack(uint4 x,int col) {
        unsigned hi=col<8?x.x:x.y,lo=col<8?x.z:x.w;
        unsigned hi_bits=(col&1)?(hi&0xffff0000u):(hi<<16);
        unsigned lo_bits=(col&1)?(lo&0xffff0000u):(lo<<16);
        float a,b;
        std::memcpy(&a,&hi_bits,4);
        std::memcpy(&b,&lo_bits,4);
        return double(a)+b;
    }

    void stages() {
        if(len<16) return;
        if(!ws || ws>size_t(20736)*m) std::exit(8);
        launch(2);
        GPU(cudaStreamSynchronize(stream));
        Difference qerr,kerr,terr,rerr,gerr;
        a100_delta::Tile tile;
        for(int chunk:{0,batch*(len/16)-1}) {
            GPU(cudaMemcpy(&tile,workspace.p+sizeof(tile)*chunk,sizeof(tile),cudaMemcpyDeviceToHost));
            int base=(chunk/(len/16))*len+(chunk%(len/16))*16;
            for(int h0:{0,3,8,15}) {
                const auto &keys=tile.keys[h0];
                double q[16][128],k[16][128];
                for(int i=0;i<16;i++) {
                    const float *u=x.data()+(base+i)*8192+h0*128;
                    double qq=1.e-6,kk=1.e-6;
                    for(int j=0;j<128;j++) {
                        qq+=double(u[j])*u[j];
                        kk+=double(u[2048+j])*u[2048+j];
                    }
                    for(int j=0;j<128;j++) {
                        q[i][j]=u[j]/std::sqrt(qq*128.);
                        k[i][j]=u[2048+j]/std::sqrt(kk);
                        int lane=4*(i%8)+(j%8)/2;
                        qerr.add(unpack(keys.q[j/16][i/8][lane],j%16),q[i][j]);
                        kerr.add(unpack(keys.k[j/16][i/8][lane],j%16),k[i][j]);
                    }
                }
                for(int head:{2*h0,2*h0+1}) {
                    const auto &gate=tile.gates[head];
                    double beta[16],g[16],T[16][16]={};
                    double pre=1.,suf=1.;
                    for(int i=0;i<16;i++) {
                        double a=ab[(base+i)*64+head]+double(float(bias[head]));
                        g[i]=std::exp(-std::exp(double(float(decay[head])))*std::log1p(std::exp(a)));
                        beta[i]=1./(1.+std::exp(-double(ab[(base+i)*64+32+head])));
                        pre*=g[i];
                        gerr.add(gate.pre[i],pre);
                    }
                    for(int i=15;i>=0;i--) {
                        gerr.add(gate.suf[i],suf);
                        suf*=g[i];
                    }
                    for(int i=0;i<16;i++) {
                        T[i][i]=beta[i];
                        double v=1.;
                        for(int j=15;j>=0;j--) {
                            double kk=0.,qk=0.;
                            for(int d=0;d<128;d++) {
                                kk+=k[i][d]*k[j][d];
                                qk+=q[i][d]*k[j][d];
                            }
                            if(j<i) for(int r=0;r<=j;r++) T[i][r]-=v*kk*beta[i]*T[j][r];
                            int lane=4*(i%8)+(j%8)/2;
                            rerr.add(unpack(gate.r[i/8][lane],j),j<=i?v*qk:0.);
                            if(j<=i) v*=g[j];
                        }
                        for(int j=0;j<16;j++) {
                            int lane=4*(i%8)+(j%8)/2;
                            terr.add(unpack(gate.t[i/8][lane],j),T[i][j]);
                        }
                    }
                }
            }
        }
        std::printf(",\"q_rel\":%.4g,\"k_rel\":%.4g,\"solve_rel\":%.4g,\"intra_rel\":%.4g,\"gate_rel\":%.4g",
                    qerr.relative(),kerr.relative(),terr.relative(),rerr.relative(),gerr.relative());
        if(std::max({qerr.relative(),kerr.relative(),terr.relative(),rerr.relative(),gerr.relative()})>2.e-5) {
            std::puts(",\"ok\":false}");
            std::exit(9);
        }
        double prep=time(2,1),recur=time(3,1);
        std::printf(",\"prepare_us\":%.3f,\"recur_us\":%.3f",prep,recur);
    }

    void validate() {
        run(false,ref,base_state);
        run(true,out,final_state);
        Difference yc,hc,ye,he;
        cpu(yc,hc);
        replay();
        for(size_t i=0;i<out.size();++i) ye.add(out[i],ref[i]);
        for(size_t i=state_words;i<h.size();++i) he.add(final_state[i],base_state[i]);
        std::printf("{\"batch\":%d,\"len\":%d,\"workspace\":%zu,\"cpu_y\":%.4g,\"cpu_h\":%.4g,"
                    "\"y_rel\":%.4g,\"h_rel\":%.4g,\"y_abs\":%.4g,\"h_abs\":%.4g",
                    batch,len,ws,yc.relative(),hc.relative(),ye.relative(),he.relative(),ye.peak,he.peak);
        if(yc.relative()>5.e-6 || hc.relative()>5.e-6 || ye.relative()>2.e-5 || he.relative()>2.e-5 ||
           ye.peak>5.e-6 || he.peak>3.e-5 || (len<16 && (ye.peak || he.peak))) {
            std::puts(",\"ok\":false}");
            std::fflush(stdout);
            std::exit(6);
        }
        stages();
        int copies = std::min((int(dstate.n/state_words)-1)/batch,std::max(1,512/m));
        double b=time(false,1), a=time(true,1);
        double br=copies==1?b:time(false,copies),ar=copies==1?a:time(true,copies);
        convolution(copies);
        std::printf(",\"warm_base_us\":%.3f,\"warm_fast_us\":%.3f,\"rotations\":%d,\"base_us\":%.3f,\"fast_us\":%.3f}\n",b,a,copies,br,ar);
        std::fflush(stdout);
    }
};

static void packed() {
    constexpr int widths[]={1,15,16,17,31,32,33,127};
    constexpr int count=sizeof(widths)/sizeof(int);
    Trial trial(1,272);
    std::array<int2,count> pieces;
    int start=0;
    for(int i=0;i<count;i++) {
        pieces[i]={start,widths[i]};
        for(int j=0;j<widths[i];j++) trial.rows[start++].slot=(5*i)%count;
    }
    if(start!=trial.m) std::exit(14);
    Array<int2> spans(count);
    spans.upload(pieces.data());
    trial.drows.upload(trial.rows.data());
    GPU(cudaStreamSynchronize(nullptr));
    std::vector<float> expected(count*3*state_words),actual(expected.size());
    auto stream=trial.stream;
    float *state=trial.dstate.p+state_words;
    auto run=[&](bool grouped) {
        GPU(cudaMemsetAsync(trial.dstate.p,0xb7,expected.size()*4,stream));
        GPU(cudaMemsetAsync(trial.dy.p,0xff,trial.dy.n*4,stream));
        if(grouped) {
            packed_delta<3>(stream,trial.drows.p,spans.p,count,127,trial.dx.p,trial.dab.p,
                            trial.da.p,trial.db.p,state,trial.dy.p,trial.workspace.p);
        } else {
            for(auto span:pieces)
                fast_delta<3>(stream,trial.drows.p+span.x,1,span.y,trial.dx.p+span.x*8192,
                              trial.dab.p+span.x*64,trial.da.p,trial.db.p,state,
                              trial.dy.p+span.x*4096,trial.workspace.p);
        }
        GPU(cudaGetLastError());
        GPU(cudaStreamSynchronize(stream));
        trial.dy.read(grouped ? trial.out.data() : trial.ref.data());
        GPU(cudaMemcpy(grouped ? actual.data() : expected.data(),trial.dstate.p,
                       expected.size()*4,cudaMemcpyDeviceToHost));
    };
    run(false);
    run(true);
    if(std::memcmp(actual.data(),expected.data(),expected.size()*4)
            || std::memcmp(trial.out.data(),trial.ref.data(),trial.dy.n*4)) std::exit(15);
}

int main(int argc,char **argv) {
    if(argc>1) {
        for(int i=1;i<argc;i++){
            int b=0,l=0;
            if(std::sscanf(argv[i],"%dx%d",&b,&l)!=2 || b<1 || b>64 || l<1 || l>8192/b) return 1;
            Trial(b,l).validate();
        }
        return 0;
    }
    for(int b:{1,2,4,8,16,32,64}) Trial(b,1).validate();
    for(int l:{2,3,4,7,8,9,15,16,17,31,32,33,64,128,256,512,1024,2048,4096}) Trial(1,l).validate();
    Trial(1,1023).validate();
    Trial(1,8192).validate();
    Trial(32,4).validate();
    Trial(5,7).validate();
    Trial(64,8).validate();
    Trial(8,16).validate();
    Trial(4,33).validate();
    Trial(3,63).validate();
    Trial(2,127).validate();
    Trial(2,128).validate();
    Trial(4,512).validate();
    packed();
    return 0;
}
