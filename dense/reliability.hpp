// Online residual calibration from relative log-likelihoods. Model j
// contributes its score on the path decoded so far, and a fading history of
// its excess cost for two horizons on this lane. No future symbols are read.
#pragma once
struct Reliability {
    static constexpr unsigned M=24, H=24, T=144, D=48;
    struct Lane {
        float last[M]{}, recent[M]{}, document[M]{};
    };
    std::vector<Lane> stats;
    Lane* doc=nullptr;
    const int16_t* sigmoid=nullptr;
    const float* gain=nullptr;
    alignas(64) float path[M]{}, score[D]{}, tag[T]{}, gate[H]{}, value[H]{};
    alignas(64) float control[H][T]{}, logits[H][D]{};
    int pos[M]{};
    bool paired=false;
    float alpha=0, rg=0, rv=0;
    void init(const Config& cfg, const int16_t* s, const float* g) {
        stats.resize(cfg.lanes);
        sigmoid=s;
        gain=g;
        paired=cfg.paired;
        alpha=150*.00001f;
        uint32_t seed=3613623;
        for (auto& u:control)
            for (auto& x:u) {
                seed=1664525*seed+1013904223;
                x=(float(seed>>16)-32768.f)*(.12f/32768.f);
            }
    }
    void begin(int lane) {
        doc=&stats[lane];
        std::fill_n(path,M,0.f);
        for (unsigned j=0;j<M;++j) {
            tag[2*M+j]=doc->last[j];
            tag[3*M+j]=doc->recent[j];
            tag[4*M+j]=doc->document[j];
        }
    }
    float predict(const float* x,float z,int step,int order,int e,int certain,int g,int m,
                         int longest,int repeat,int recent,int previous_loss,int group,int run) {
        // sigmoid takes full log-odds, mixer features are in quarter logits.
        const unsigned ids[M]={0,1,16,24,28,32,36,44,96,100,128,144,156,160,168,
                               176,183,186,196,204,212,236,
                               paired ? 304u : 240u, paired ? 305u : 272u};
        float combined=std::clamp(z*.25f,-2.75f,2.75f);
        for(unsigned j=0;j<M;++j) {
            float s=j?x[ids[j]]:combined;
            pos[j]=sigmoid[12288+std::clamp(int(s*4096),-12288,12288)];
            tag[j]=std::abs(s)*.67f;
            tag[M+j]=std::clamp((path[j]-path[0])*.6f,-2.f,2.f);
            score[j]=s;
            score[M+j]=s-combined;
        }
        auto u=tag+5*M;
        u[0]=1;
        u[1]=step*.125f;
        u[2]=order*.25f;
        u[3]=certain;
        u[4]=e*.125f;
        u[5]=g*m;
        u[6]=std::abs(g);
        u[7]=std::abs(m);
        u[8]=longest*.25f;
        u[9]=log2floor(repeat+1)*.25f;
        u[10]=recent;
        u[11]=std::min(previous_loss,16)*.125f;
        u[12]=group==4;
        u[13]=!group;
        u[14]=group==1;
        u[15]=run*.125f;
        u[16]=x[194];
        u[17]=x[195];
        u[18]=x[202];
        u[19]=x[210];
        u[20]=x[218];
        u[21]=x[226];
        u[22]=x[234];
        u[23]=std::min(3.f,-path[0]*.35f);
        float correction=0;
        for(unsigned i=0;i<H;++i) {
            float z=Blend::dot<T>(control[i],tag);
            gate[i]=z/(1.f+std::abs(z));
            value[i]=Blend::dot<D>(logits[i],score);
            correction+=gate[i]*value[i];
        }
        rg=alpha*23.f/(12.f+Blend::dot<T>(tag,tag));
        rv=alpha*16.f/(8.f+Blend::dot<D>(score,score));
        return correction;
    }
    void observe(int prob_one,int bit) {
        // The first row is the reference loss of the actual bit coder.
        pos[0]=prob_one;
        for(unsigned j=0;j<M;++j) path[j]+=gain[bit?pos[j]:UNIT-pos[j]]-gain[UNIT];
        const float err=float(bit)-prob_one*(1.f/UNIT);
        for(unsigned i=0;i<H;++i) {
            float a=1.f-std::abs(gate[i]);
            float gc=rg*err*std::clamp(value[i],-5.f,5.f)*a*a;
            float gv=rv*err*gate[i];
            for(unsigned j=0;j<T;++j) control[i][j]+=gc*tag[j];
            for(unsigned j=0;j<D;++j) logits[i][j]+=gv*score[j];
        }
    }
    void finish() {
        for(unsigned j=0;j<M;++j) {
            float v=std::clamp((path[j]-path[0])*.33f,-2.f,2.f);
            doc->last[j]=v;
            doc->recent[j]+=(v-doc->recent[j])*.125f;
            doc->document[j]+=(v-doc->document[j])*.0078125f;
        }
    }
};
