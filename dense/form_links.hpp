// All canonical characters are known here. The spelling of a new occurrence
// is visible only after its own bit has been decoded by observe().
#pragma once
struct FormLinks {
    static constexpr int D=128, H=24, N=8192, M=9;
    struct alignas(64) Vec { float v[D]{}; };
    std::vector<Vec> rows;
    Vec x, layer[H];
    float activation[H]{}, out[H]{};
    unsigned keys[M]{};
    uint32_t hash[5]{};
    const uint16_t* text;
    const uint8_t* type;
    unsigned n,mask;
    std::vector<uint32_t> last;
    std::vector<uint16_t> pairs;
    std::vector<uint32_t> totals;
    std::vector<int8_t> known;
    static constexpr float rate=60*1.e-5f;
    FormLinks(const uint16_t* src,const uint8_t* types,unsigned length,unsigned memory_bits):
        rows(N),text(src),type(types),n(length),mask((1u<<std::clamp(memory_bits-1,16u,24u))-1),
        last(mask+1),pairs(mask+1),totals(65536),known(n) {
        for (unsigned j=0;j<n;++j) {
            ++totals[text[j]];
            if (j) {
                auto& count=pairs[paircode(j)];
                if (count<65535) ++count;
            }
        }
        uint32_t seed=69126;
        for(auto& v:layer) for(float& w:v.v) {
            seed=seed*1664525+1013904223;
            w=(int(seed>>16)-32768.f)*(.11f/32768.f);
        }
    }
    unsigned paircode(unsigned i) const {
        return scramble((uint32_t(text[i-1])<<16)|text[i])&mask;
    }
    float coherence(unsigned i) const {
        if (!i || i>=n) return 0;
        float joint=(pairs[paircode(i)]+.5f)*n;
        float expected=float(totals[text[i-1]])*totals[text[i]];
        return std::clamp(.16f*std::log(joint/expected),-1.f,2.f);
    }
    static float dot(const Vec& w,const Vec& y) {
        float a[8]{};
        for(int i=0;i<D;i+=8) for(int j=0;j<8;++j) a[j]+=w.v[i+j]*y.v[i+j];
        float z=0;
        for(float u:a) z+=u;
        return z;
    }
    static void update(Vec& w,const Vec& y,float a) {
        for(int i=0;i<D;++i) w.v[i]+=a*y.v[i];
    }
    float scale=0;
    float predict(const View& v,const Style& h,float z,unsigned group) {
        unsigned p=v.pos;
        int side=h.last?2*int(h.history&1)-1:0;
        auto get=[&](int64_t i)->uint64_t {return uint64_t(i)<n?text[i]+1u:0;};
        auto c=get(p),l=get(int64_t(p)-1),r=get(p+1);
        auto ll=get(int64_t(p)-2),rr=get(p+2);
        auto raw=x.v;
        std::fill_n(raw,D,0.f);
        const int dir[2]={side,v.prior};
        const unsigned span=h.last?p+1-h.last:4096;
        float trust=std::clamp(z*.22f,-2.f,2.f);
        int marks=0,other=0;
        float low=1.f,high=-1.f;
        for(unsigned i=0;i<std::min(span,24u) && i<p;++i) {
            int kind=type[text[p-i-1]];
            marks+=(kind==4);
            other+=(kind!=0);
            float m=coherence(p-i);
            low=std::min(low,m);
            high=std::max(high,m);
        }
        float A=coherence(p),B=coherence(p+1);
        float align=.2f*log2floor(h.run+1);
        {
            raw[0]=1;
            raw[1]=trust;
            raw[2]=std::abs(trust);
            raw[3]=side;
            raw[4]=v.prior;
            raw[5]=v.soon;
            raw[6]=v.left_style;
            raw[7]=v.right_style;
            raw[8]=align;
            raw[9]=A;
            raw[10]=B;
            raw[11]=low;
            raw[12]=high;
            raw[13]=marks>0;
            raw[14]=other>0;
            raw[15]=.2f*log2floor(std::min(1024u,span));
            for(unsigned k=0;k<2;++k) {
                int s=dir[k];
                float* f=raw+16+16*k;
                f[0]=s*A; f[1]=s*B;
                f[2]=s*coherence(p-1);
                f[3]=s*coherence(p+2);
                f[4]=s*low; f[5]=s*high;
                f[6]=s*(marks>0); f[7]=s*(other>0);
                f[8]=s*(marks>1); f[9]=s*(span==1);
                f[10]=s*(marks==0 && span<4);
                f[11]=s*align; f[12]=s*(h.run==1);
                f[13]=s*(v.next_gap==1);
                f[14]=s*(A>B);
                f[15]=s*(A>.5f);
            }
        }
        uint64_t contexts[5]={c,(c<<16)|l,(c<<16)|r,(c<<32)|(l<<16)|r,
                              ((ll<<48)|(l<<32)|(r<<16)|rr)^scramble(c)};
        unsigned longest=0;
        float best=0;
        for(unsigned j=0;j<5;++j) {
            uint64_t mixed=scramble(contexts[j]^(0x8a3ddf8ef4982e09ULL*(j+1)));
            hash[j]=mixed&mask;
            if(!last[hash[j]]) continue;
            unsigned t=last[hash[j]]-1;
            if(text[t]!=text[p]) continue;
            int lbl=known[t];
            unsigned a=0,b=0;
            while(a<64 && a<std::min(p,t) && text[p-a-1]==text[t-a-1]) ++a;
            while(b<64 && b+1<n-std::max(p,t) && text[p+b+1]==text[t+b+1]) ++b;
            unsigned width=a+b;
            if(width>longest) {longest=width;best=lbl;}
            auto s=raw+48+12*j;
            s[0]=lbl;
            s[1]=lbl*(p-t<2048);
            s[2]=lbl*.25f*log2floor(1+a);
            s[3]=lbl*.25f*log2floor(1+b);
            s[4]=lbl*.25f*log2floor(1+width);
            s[5]=lbl*(width>4);
            s[6]=lbl*(width>8);
            s[7]=lbl*(a && b);
            s[8]=lbl*(width>=span);
            s[9]=a>=span?lbl:0;
            s[10]=v.prior==lbl?lbl:0;
            s[11]=lbl*side;
        }
        raw[108]=best;
        raw[109]=.2f*log2floor(longest+1);
        raw[110]=best*raw[109];
        raw[111]=best*side;
        for(unsigned i=0;i<8;++i) {
            raw[112+i]=h.n>i?2*int((h.history>>i)&1)-1:0;
            raw[120+i]=raw[112+i]*side;
        }
        keys[0]=group;
        keys[1]=8+std::min(31u,span);
        keys[2]=40+std::min(15u,log2floor(h.run+1))*4+(marks>0)*2+(other>0);
        keys[3]=104+std::min(31u,longest);
        keys[4]=136+(h.history&255);
        keys[5]=392+unsigned(v.prior+1)*3+v.soon+1;
        keys[6]=404+unsigned(c)%4096;
        keys[7]=4500+unsigned(l)%1792;
        keys[8]=6292+unsigned(r)%1792;
        float correction=0;
        for(unsigned k:keys) correction+=dot(rows[k],x);
        for(unsigned i=0;i<H;++i) {
            float q=dot(layer[i],x);
            activation[i]=q/(1+std::abs(q));
            correction+=out[i]*activation[i];
        }
        scale=rate*40/(dot(x,x)+14.f);
        return correction;
    }
    void observe(unsigned p,int bit,float error) {
        known[p]=bit?1:-1;
        for(unsigned k:hash) last[k]=p+1;
        const float rates[M]={.24f,.45f,.45f,.45f,.5f,.55f,1.65f,1.15f,1.15f};
        for(int j=0;j<M;++j) update(rows[keys[j]],x,scale*error*rates[j]);
        for(int i=0;i<H;++i) {
            float a=1-std::abs(activation[i]);
            update(layer[i],x,scale*4*error*a*a*out[i]);
            out[i]+=rate*2.f*error*activation[i];
        }
    }
};
