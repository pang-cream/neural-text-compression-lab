// Factorized bilinear calibration. A small summary of confidence, history
// strength and local losses modulates linear mixtures of the real predictors.
// Both sides update after each transmitted bit, with no saved parameters.
#pragma once

struct Blend {
    static constexpr int H=16, SIDE=80;
    struct Lane {
        float loss[4]{}, copy[4]{}, neural[4]{}, actual=0.f;
        int match=-1, guess=-1, run=0;
    };
    std::vector<Lane> lanes;
    std::vector<unsigned> visits;
    alignas(64) float mask[H][SIDE]{}, values[H][INPUTS]{};
    alignas(64) float tag[SIDE]{}, gate[H]{}, value[H]{};
    float xrate=0, trate=0, decay=1, alpha=0;
    int flags=0;
    Lane* doc=nullptr;

    template<int N>
    static float dot(const float* a,const float* b) {
        float sums[8]{};
        for (int k=0;k<N;k+=8)
            for (int j=0;j<8;++j) sums[j]+=a[k+j]*b[k+j];
        float v=0;
        for (float s:sums) v+=s;
        return v;
    }
    void init(const Config& cfg,int f) {
        flags=f;
        lanes.resize(cfg.lanes);
        visits.resize(32768);
        alpha=flags&16777216?.0016f:.0006f;
        uint32_t seed=199947;
        for (auto& row:mask)
            for (auto& v:row) {
                seed=seed*1664525u+1013904223u;
                v=(float(seed>>16)-32768.f)*(.15f/32768.f);
            }
    }
    void begin(unsigned t,int idx,int best,int guess,int longest,int repeat,int recent,int location) {
        if (flags&67108864)
            decay=std::clamp(3.4f/std::sqrt(1.f+t*(1.f/600000)),.42f,3.f);
        doc=&lanes[idx];
        doc->match=best;
        doc->guess=guess;
        doc->actual=0;
        tag[0]=1;
        tag[1]=longest*.25f;
        tag[2]=log2floor(repeat+1)*.25f;
        tag[3]=recent;
        tag[4]=location*.125f;
        tag[5]=float(best==guess);
        tag[6]=std::min(2.f,doc->run*.25f);
        tag[7]=float(longest>1);
        for (int i=0;i<4;++i) {
            tag[8+i]=doc->loss[i]*.125f;
            tag[12+i]=doc->copy[i];
            tag[16+i]=doc->neural[i];
        }
    }
    float scale(int i) {
        if (!(flags&33554432)) return decay;
        unsigned n=visits[i]++;
        float s=2.8f/std::sqrt(std::sqrt(1.f+.00025f*n));
        return decay*std::clamp(s,.33f,2.8f);
    }
    float forward(float z,const float* x,int step,int order,int evidence,int certain,
                  int freq,int g,int m, Cell* const* active) {
        tag[20]=std::abs(std::clamp(z,-10.f,10.f))*.2f;
        tag[21]=std::min(2.f,doc->actual*.125f);
        tag[22]=step*.125f;
        tag[23]=order*.25f;
        tag[24]=evidence*.125f;
        tag[25]=certain;
        tag[26]=freq*.125f;
        tag[27]=float(g*m);
        tag[28]=std::abs(m);
        tag[29]=std::abs(g);
        tag[30]=std::abs(x[1]);
        tag[31]=std::abs(x[16]);
        for (int i=0;i<8;++i) {
            auto* c=active[i];
            tag[32+i]=c->last?log2floor(c->count[0]+c->count[1]+1)*.125f:0.f;
            tag[40+i]=c->last && (!c->count[0] || !c->count[1]);
            tag[48+i]=c->last?std::abs(x[16+i*4]):0.f;
            tag[56+i]=c->last?log2floor(c->run+1)*.25f:0.f;
        }
        constexpr int keys[]={96,100,104,108,128,132,138,144,150,158,160,168,176,181,183,187};
        for (int i=0;i<16;++i) tag[64+i]=std::abs(x[keys[i]]);
        float extra=0;
        for (int i=0;i<H;++i) {
            float t=dot<SIDE>(mask[i],tag);
            gate[i]=t/(1.f+std::abs(t));
            value[i]=dot<INPUTS>(values[i],x);
            extra+=gate[i]*value[i];
        }
        xrate=alpha*40.f/(16.f+dot<INPUTS>(x,x));
        trate=alpha*50.f/(24.f+dot<SIDE>(tag,tag));
        return extra;
    }
    void observe(const float* x,int p,int b) {
        if (flags&8388608) {
            float error=b-p*(1.f/UNIT);
            for (int i=0;i<H;++i) {
                float f=1.f-std::abs(gate[i]);
                float dv=xrate*gate[i]*error;
                float dm=trate*std::clamp(value[i],-6.f,6.f)*error*f*f;
                for (int j=0;j<INPUTS;++j) values[i][j]+=dv*x[j];
                for (int j=0;j<SIDE;++j) mask[i][j]+=dm*tag[j];
            }
        }
        int prob=b?p:UNIT-p;
        doc->actual+=14.f-log2floor(prob);
    }
    void finish(int id) {
        bool match=doc->match==id;
        doc->run=match?doc->run+1:0;
        for (int i=0;i<4;++i) {
            float r=1.f/(1u<<(3*i));
            doc->loss[i]+=r*(doc->actual-doc->loss[i]);
            doc->copy[i]+=r*(float(match)-doc->copy[i]);
            doc->neural[i]+=r*(float(doc->guess==id)-doc->neural[i]);
        }
    }
};
