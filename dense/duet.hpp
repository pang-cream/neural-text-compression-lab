// Bayesian conditioning of a two-model mixture inside a binary path.
// Both next-symbol distributions are available before the first bit.
// A path always advances using the real decoded bit. The second model's top
// guess, conditionals and likelihoods are regenerated, never put on disk.
#pragma once
struct Duet {
    struct Lane {
        float advantage[3]{};
        float agreement=0;
        float first=0,second=0;
    };
    std::vector<Lane> lanes;
    double a=0, b=0;
    int top=0, left=0, right=0;
    float prior=.68f;
    Lane* history=nullptr;
    void init(const Config& cfg) {
        int pct=setting("BRG_PRIMARY_PERCENT",68);
        if(!cfg.neural || pct<1 || pct>99) throw std::runtime_error("invalid mixture prior");
        prior=pct*.01f;
        lanes.resize(cfg.lanes);
    }
    void begin(int lane, int other) {
        history=&lanes[lane];
        top=other;
        a=b=1.;
    }
    static float value(int p,const float* logits) {
        return logits[UNIT-p]-logits[p];
    }
    int prepare(int p,int q,int primary,int g,int h,const float* logits,float* x) {
        left=p;
        right=q;
        double w=a*prior/(a*prior+b*(1.-prior));
        int combined=std::clamp(int(w*p+(1.-w)*q+.5),1,UNIT-1);
        const bool agree=primary==top;
        float u=value(p,logits), v=value(q,logits);
        float delta=value(combined,logits);
        float consistency=float((a-b)/(a+b));
        x[0]=u;
        x[1]=v;
        x[2]=u-delta;
        x[3]=v-delta;
        x[4]=consistency;
        x[5]=float(h);
        x[6]=agree?g:0;
        x[7]=float(agree);
        x[8]=u*v<0?u:0;
        x[9]=u*v<0?v:0;
        x[10]=agree?u:0;
        x[11]=agree?v:0;
        x[12]=float(g*h);
        x[13]=std::abs(u)>std::abs(v)?u:v;
        x[14]=std::min(std::abs(u),std::abs(v));
        x[15]=delta*(std::abs(u-v)>.5f);
        for(int i=0;i<3;++i) {
            float t=history->advantage[i];
            x[16+2*i]=t;
            x[17+2*i]=(u-v)*t;
        }
        x[22]=history->first-history->second;
        x[23]=history->agreement;
        x[24]=consistency*(u-v);
        x[25]=g?u:0;
        x[26]=h?v:0;
        x[27]=std::abs(u-v);
        x[28]=float(a)*u;
        x[29]=float(b)*v;
        x[30]=(w<.5)?v:u;
        x[31]=history->agreement*delta;
        return combined;
    }
    void observe(int bit) {
        a*=(bit?UNIT-left:left)*(1./UNIT);
        b*=(bit?UNIT-right:right)*(1./UNIT);
    }
    void finish(int primary,int word) {
        float advantage=float((a-b)/(a+b));
        for(int i=0;i<3;++i) {
            auto& score=history->advantage[i];
            score+=(advantage-score)*(1.f/(1u<<(3*i)));
        }
        history->agreement+=(float(primary==top)-history->agreement)*.03125f;
        history->first+=(float(primary==word)-history->first)*.0625f;
        history->second+=(float(top==word)-history->second)*.0625f;
    }
};
