// Adaptive reconstruction of the original spelling after the canonical text
// has already been decoded. Positive span uses a stored majority flag, while
// negative span codes every |span|-th ambiguous position first. The latter
// costs one real arithmetic decision per anchor, exactly as for all other IDs.
#include "range.hpp"
#include <memory>

namespace spelling {
using dense::Cell;
using dense::UNIT;
using dense::log2floor;
using dense::scramble;
constexpr int INPUTS=192;
#include "network.hpp"
constexpr unsigned TABLES=36, HEADS=11;
struct alignas(64) Head { float w[INPUTS]; };
struct Style {
    uint32_t last=0, run=0, history=0, last_id=0, n=0;
    float rolling[7]={.5f,.5f,.5f,.5f,.5f,.5f,.5f};
};
struct View {
    unsigned pos, next_gap;
    int prior, soon, distance, span;
    bool anchors;
    int needed=0, remaining=0;
    int left_style=0, right_style=0;
    unsigned left_gap=0, right_gap=0;
};
#include "form_links.hpp"

struct Forms {
    std::unique_ptr<FormLinks> context;
    const uint16_t* data;
    const uint8_t* groups;
    unsigned size;
    uint32_t mask, time=0;
    std::vector<Cell> memory;
    std::vector<Head> net;
    std::array<Style,16> styles{};
    float gain[65536], x[INPUTS]{};
    Cell* selected[TABLES]{};
    uint32_t tags[TABLES]{}, heads[HEADS]{};
    float lr, norm;
    Calibrator hidden;

    Forms(const uint16_t* base,const uint8_t* groups,unsigned n,unsigned memory_bits,int rate):
          data(base),groups(groups),size(n),mask((1u<<memory_bits)-1),
          memory(mask+1),net(32768),lr(rate*.0001f) {
        for (int i=0;i<65536;++i) gain[i]=.25f*std::log(i+.2);
    }
    unsigned get(int64_t i) const {
        return uint64_t(i)<size?data[i]+1u:0;
    }
    unsigned type(unsigned id) const { return id?groups[id-1]:7; }
    int score(const View& v,unsigned group) {
        const uint64_t c=get(v.pos), l=get(int64_t(v.pos)-1), r=get(int64_t(v.pos)+1);
        const uint64_t ll=get(int64_t(v.pos)-2), rr=get(int64_t(v.pos)+2);
        const uint64_t lll=get(int64_t(v.pos)-3), rrr=get(int64_t(v.pos)+3);
        auto& h=styles[group];
        unsigned run=std::min(15u,log2floor(h.run+1));
        unsigned gap=std::min(15u,log2floor(v.pos+1-h.last));
        unsigned after=std::min(15u,log2floor(v.next_gap+1));
        unsigned other=std::min(15u,log2floor(v.distance+1));
        int prev=h.history&1;
        int sign=2*prev-1;
        int prior=group<2?v.prior:0;
        int soon=group<2?v.soon:0;
        unsigned pair=type(l)*8+type(r);
        unsigned hint=(prior+1)*3+(soon+1);
        uint64_t lc=(l<<16)|c, rc=(r<<16)|c, lrkey=(l<<16)|r;
        uint64_t both=(c<<32)|lrkey, left=(ll<<32)|lc, right=(rr<<32)|rc;
        uint64_t pc=(uint64_t(h.last_id)<<16)|c;
        uint64_t keys[TABLES]={
            0, group, h.history&1, h.history&7, h.history&255,
            (h.history&31)*16+gap, c,lc,rc,both,left,right,lrkey,
            l,r,c*2+prev,lc*2+prev,rc*2+prev,pc,c*256+(h.history&255),
            c*32+gap*2+prev, (uint64_t(h.last_id)<<1)|prev, left<<16|r,
            right<<16|l, scramble(left)^right, (ll<<16)|c,(rr<<16)|c,
            (lll<<48)|left, (rrr<<48)|right, (lc*32+gap*2+prev),
            (rc*32+gap*2+prev), (pc<<1)|prev, c*16+hint, lc*16+hint, rc*16+hint,
            c*1024+pair*16+hint
        };
        x[0]=1;
        x[1]=sign;
        x[2]=sign*gain[std::min(65535u,h.run)];
        x[3]=sign*float(gap)*.25f;
        x[4]=prior;
        x[5]=soon;
        x[6]=prior*float(other)*.25f;
        x[7]=(sign==prior)?prior:0;
        x[8]=prior*float(gap)*.25f;
        x[9]=prior*float(run)*.25f;
        for (int j=0;j<8;++j) x[10+j]=h.n>unsigned(j)?int((h.history>>j)&1)*2-1:0;
        for (int j=0;j<7;++j) {
            unsigned p=unsigned(32768.f*h.rolling[j]);
            x[18+j]=gain[std::min(p,32768u)]-gain[32768-std::min(p,32768u)];
        }
        x[25]=sign*(h.rolling[3]>.85f||h.rolling[3]<.15f);
        x[26]=(v.anchors?sign:0);
        x[27]=sign*float(after)*.25f;
        x[28]=type(l)==4?sign:0;
        x[29]=type(r)==4?sign:0;
        x[30]=(int(run)-int(gap))*.125f;
        x[31]=prior*std::min(4.f,float(v.distance)/std::max(1,v.span));
        if (prior && v.remaining) {
            x[26]=std::clamp(float(v.needed)/v.remaining,-1.f,2.f);
            x[30]=prior*float(v.needed>0 && v.needed<=v.remaining);
        }
        unsigned highest=0;
        for (unsigned j=0;j<TABLES;++j) {
            auto hash=scramble(keys[j]^(uint64_t(group*TABLES+j+1)*0x9e3779b97f4a7c15ULL));
            auto* a=selected[j]=&memory[hash&mask];
            auto tag=tags[j]=uint32_t(hash>>32)|1;
            int k=32+4*j;
            if (a->tag!=tag) {
                x[k]=x[k+1]=x[k+2]=x[k+3]=0;
                continue;
            }
            x[k]=gain[a->count[1]]-gain[a->count[0]];
            x[k+1]=gain[a->adapt[1]]-gain[a->adapt[0]];
            int last=a->bit?1:-1;
            x[k+2]=last*(time-a->last<256?1.f:.2f);
            x[k+3]=last*gain[a->run];
            if (j>=6 && j<=11) highest=j-5;
        }
        for (int j=0;j<8;++j) {
            const int k=32+4*(j+6);
            x[176+2*j]=x[k]*float(prev);
            x[177+2*j]=x[k]*float(prior!=0 && prior==sign);
        }
        if (group<2 && (v.left_style || v.right_style)) {
            // Only decoded first-pass spellings on either side are available.
            x[8]=v.left_style;
            x[9]=v.right_style;
            x[26]=v.left_style==v.right_style?v.left_style:0;
            x[30]=float(v.left_style)*log2floor(v.left_gap+1)*.25f;
            x[31]=float(v.right_style)*log2floor(v.right_gap+1)*.25f;
        }
        heads[0]=group;
        heads[1]=16+std::min(12000u,unsigned(c));
        heads[2]=12100+group*32+run*2+prev;
        heads[3]=12700+group*32+gap*2+prev;
        heads[4]=13300+group*256+(h.history&255);
        heads[5]=17400+group*128+highest*16+gap;
        heads[6]=19500+group*256+std::min(15u,log2floor(c))*16+run;
        heads[7]=23700+pair*32+gap*2+prev;
        heads[8]=25800+hint*256+other*16+gap;
        heads[9]=28200+highest*256+after*16+run;
        heads[10]=30100+(v.anchors?1024:0)+unsigned(h.rolling[3]*15.99f)*64+run*4+prev*2+(gap>2);
        float z=0, energy[8]{};
        for (unsigned j=0;j<HEADS;++j) {
            const auto* w=net[heads[j]].w;
            float a[8]{};
            for (unsigned k=0;k<INPUTS;k+=8)
                for (int m=0;m<8;++m) a[m]+=w[k+m]*x[k+m];
            for (auto e:a) z+=e;
        }
        for (unsigned k=0;k<INPUTS;k+=8)
            for (int m=0;m<8;++m) energy[m]+=x[k+m]*x[k+m];
        float e=0;
        for (auto v:energy) e+=v;
        norm=54.f/(24.f+e);
        z+=hidden.forward(x);
        if(context && group<2) z+=context->predict(v,h,z,group);
        // The transmitted majority and the spellings already decided within
        // this group can force the first bit. Other spelling levels still
        // need their own conditional probability.
        if (v.remaining && prior==1 && v.needed>=v.remaining) return UNIT-1;
        if (v.remaining && prior==-1 && v.needed<=1) return 1;
        return std::clamp(int(UNIT/(1+std::exp(double(-z)))+.5),1,UNIT-1);
    }
    void update(unsigned pos, unsigned group, int bit, int one) {
        ++time;
        auto& h=styles[group];
        const float rates[HEADS]={.2f,2.f,.65f,.75f,1.f,.75f,.8f,.65f,.65f,.55f,.55f};
        float error=bit-one*(1.f/UNIT);
        if(context && group<2) context->observe(pos,bit,error);
        hidden.update(x,error);
        for (unsigned j=0;j<HEADS;++j) {
            float d=rates[j]*lr*norm*error;
            auto* w=net[heads[j]].w;
            for (unsigned k=0;k<INPUTS;++k) w[k]+=d*x[k];
        }
        for (unsigned j=0;j<TABLES;++j) {
            auto* a=selected[j];
            if (a->tag!=tags[j]) {
                *a={};
                a->tag=tags[j];
            }
            a->add(bit,time);
        }
        advance(h,pos,bit);
    }
    void advance(Style& h,unsigned pos,int bit) {
        h.run=(h.history&1)==unsigned(bit)?h.run+1:1;
        h.last=pos+1;
        h.last_id=get(pos);
        h.history=h.history*2+bit;
        ++h.n;
        for (int j=0;j<7;++j)
            h.rolling[j]+=(bit-h.rolling[j])*(1.f/(2u<<(2*j)));
    }
    uint8_t guess(const View& v,unsigned k,unsigned type) {
        double best=-1.,tail=1.;
        uint8_t id=0;
        for (unsigned j=0;j<k;++j) {
            double one=score(v,2*std::min(j,7u)+type)*(1./UNIT);
            if (tail*(1-one)>best) { best=tail*(1-one);id=j; }
            tail*=one;
        }
        return tail>best?k:id;
    }
};
}

extern "C" int brg_forms_ext(const char* path,int encode,const uint16_t* base,uint32_t length,
                         const uint8_t* extras,const uint8_t* groups,uint32_t n,uint8_t* variants,
                         int memory,uint8_t* guesses,int span,const uint8_t* flags,int rate,int version,
                         const char* pairfile,uint8_t* baseline,uint32_t* counts) {
    if (memory<15 || memory>25 || !length || !n || span<-4096 || span>4096 ||
            (span>0 && !flags) || rate<1 || rate>100 ||
            version<1 || version>5 || (version>=3 && (span!=0 || !flags)) ||
            (version==5 && (!pairfile || (guesses && (!baseline || !counts))))) return -1;
    auto close_side=[](FILE* stream){fclose(stream);};
    std::unique_ptr<FILE,decltype(close_side)> side(nullptr,close_side);
    if (version==5) {
        side.reset(fopen(pairfile,encode?"wb":"rb"));
        if (!side) return -2;
        if (baseline) std::fill_n(baseline,length,0);
        if (counts) std::fill_n(counts,4,0);
    }
    FILE* file=fopen(path,encode?"wb":"rb");
    if (!file) return -2;
    try {
        using namespace spelling;
        Range range(file,encode);
        std::unique_ptr<Range> pairs;
        if (side) pairs=std::make_unique<Range>(side.get(),encode);
        std::vector<uint32_t> indices;
        for (uint32_t i=0;i<length;++i) {
            unsigned c=base[i];
            if (c>=n || (encode && variants[i]>extras[c]))
                throw std::runtime_error("bad variant");
            if (extras[c]) indices.push_back(i);
        }
        if (guesses) std::fill_n(guesses,length,0);
        Forms model(base,groups,length,memory,rate);
        if(version>=4) model.context=std::make_unique<FormLinks>(base,groups,length,memory);
        const unsigned stride=std::max(1,-span), origin=stride/2;
        const bool by_type=version>=3;
        std::vector<uint32_t> anchors;
        if (by_type)
            for (auto i:indices)
                if (flags[base[i]]) anchors.push_back(i);
        size_t next_anchor=0;
        for (int pass=(span<0 || by_type)?0:1;pass<2;++pass) {
            model.styles={};
            int ones=0;
            for (unsigned j=pass?0:origin;j<indices.size();j+=pass?1:stride) {
                unsigned pos=indices[j], c=base[pos], limit=extras[c], type=groups[c]==1;
                if (by_type && bool(flags[c])==bool(pass)) continue;
                const bool seen=span<0 && pass && j%stride==origin;
                View v{pos, j+1<indices.size()?indices[j+1]-pos:4096, 0,0,0,std::abs(span),pass==0};
                if (by_type && pass) {
                    while (next_anchor<anchors.size() && anchors[next_anchor]<pos) ++next_anchor;
                    v.left_gap=v.right_gap=0x7fffffff;
                    if (next_anchor) {
                        unsigned k=anchors[next_anchor-1];
                        v.left_style=variants[k]?1:-1;
                        v.left_gap=pos-k;
                    }
                    if (next_anchor<anchors.size()) {
                        unsigned k=anchors[next_anchor];
                        v.right_style=variants[k]?1:-1;
                        v.right_gap=k-pos;
                    }
                    bool left=v.left_gap<=v.right_gap;
                    v.prior=left?v.left_style:v.right_style;
                    v.soon=left?v.right_style:v.left_style;
                    v.distance=std::min(4096u,std::min(v.left_gap,v.right_gap));
                    v.span=12;
                } else if (span<0 && pass) {
                    unsigned right=j+(origin+stride-(j%stride))%stride;
                    // Only previously decoded anchors are consulted in the second pass.
                    if (right<indices.size() && !seen) {
                        v.prior=variants[indices[right]]?1:-1;
                        v.distance=indices[right]-pos;
                        if (right+stride<indices.size()) v.soon=variants[indices[right+stride]]?1:-1;
                    }
                } else if (span>0) {
                    if (j%span==0) ones=0;
                    int width=std::min(unsigned(span),unsigned(indices.size())-j+j%span);
                    v.needed=width/2+1-ones;
                    v.remaining=version>=2 ? width-j%span : 0;
                    v.prior=flags[j/span]?1:-1;
                    v.distance=span-j%span;
                    if (j/span+1<((indices.size()+span-1)/span)) v.soon=flags[j/span+1]?1:-1;
                }
                // Pair two binary spelling decisions in pass one. Code the
                // event that both use the less likely choice at position 1.
                // The event and the remaining decisions use separate files.
                // No actual spelling is used to compute the event probability.
                if(pairs && !pass && limit==1) {
                    unsigned k=j+1;
                    while(k<indices.size() && !flags[base[indices[k]]]) ++k;
                    if(k<indices.size() && extras[base[indices[k]]]==1) {
                        const unsigned q=indices[k], u=groups[base[q]]==1;
                        View next{q,k+1<indices.size()?indices[k+1]-q:4096,0,0,0,0,true};
                        int p1=model.score(v,type), alt=p1<=UNIT/2;
                        int a=alt?p1:UNIT-p1;
                        // A tentative style transition estimates P(B=alt|A=alt).
                        // Restore it before scoring or training on either real bit.
                        auto old=model.styles[type];
                        model.advance(model.styles[type],pos,alt);
                        int p2=model.score(next,u);
                        model.styles[type]=old;
                        int b=alt?p2:UNIT-p2;
                        int event=std::clamp((a*b+UNIT/2)/UNIT,1,UNIT-1);
                        int both=pairs->code(UNIT-event,encode && variants[pos]==alt && variants[q]==alt);
                        // P(A=alt | not both) = a*(1-b)/(1-a*b).
                        int r=std::clamp(int(double(a)*(UNIT-b)/(UNIT-double(a)*b/UNIT)+.5),1,UNIT-1);
                        int first=both || range.code(UNIT-r,encode && variants[pos]==alt);
                        int bit=first?alt:1-alt;
                        if (counts) {
                            ++counts[0];
                            counts[1]+=both;
                            counts[2]+=both+first;
                            counts[3]+=(event>UNIT/2)!=both;
                        }
                        if(guesses) {
                            baseline[pos]=p1>UNIT/2;
                            guesses[pos]=(both || r>UNIT/2)?alt:1-alt;
                        }
                        p1=model.score(v,type);
                        model.update(pos,type,bit,p1);
                        variants[pos]=bit;
                        p2=model.score(next,u);
                        bit=first?(both?alt:1-alt):range.code(UNIT-p2,encode?variants[q]:0);
                        if(guesses) {
                            baseline[q]=p2>UNIT/2;
                            guesses[q]=first?(both?alt:1-alt):int(p2>UNIT/2);
                        }
                        model.update(q,u,bit,p2);
                        variants[q]=bit;
                        j=k;
                        continue;
                    }
                }
                if (guesses && !seen && limit>1) guesses[pos]=model.guess(v,limit,type);
                unsigned level=0;
                while (level<limit) {
                    unsigned group=2*std::min(level,7u)+type;
                    const int one=model.score(v,group);
                    if (guesses && !seen && limit==1) guesses[pos]=one>UNIT/2;
                    int actual=(seen||encode)?int(variants[pos]>level):0;
                    int bit=seen?actual:range.code(UNIT-one,actual);
                    model.update(pos,group,bit,one);
                    if (!bit) break;
                    ++level;
                }
                variants[pos]=level;
                if(baseline && guesses) baseline[pos]=guesses[pos];
                if (span>0) ones+=(level!=0);
            }
        }
        range.end();
        if(pairs) {
            pairs->end();
            if(fclose(side.release())) throw std::runtime_error("pair flag close failure");
        }
    } catch (...) {
        fclose(file);
        return -3;
    }
    return fclose(file);
}

extern "C" int brg_forms(const char* path,int encode,const uint16_t* base,uint32_t length,
                         const uint8_t* extras,const uint8_t* groups,uint32_t n,uint8_t* variants,
                         int memory,uint8_t* guesses,int span,const uint8_t* flags,int rate,int version) {
    return brg_forms_ext(path,encode,base,length,extras,groups,n,variants,memory,guesses,
                         span,flags,rate,version,nullptr,nullptr,nullptr);
}

// Optional first stage. The flags are coded without inspecting *any* of the
// original spelling decisions in the current file. At decode, all we know
// at this point is the base text and the preceding group flags.
extern "C" int brg_styles(const char* path,int encode,const uint16_t* base,uint32_t length,
                         const uint8_t* extras,const uint8_t* groups,uint32_t n,uint8_t* flags,
                         int memory,int span,int rate) {
    if (memory<15 || memory>25 || !length || !n || span<1 || span>4096 || !flags ||
            rate<1 || rate>100) return -1;
    FILE* file=fopen(path,encode?"wb":"rb");
    if (!file) return -2;
    try {
        using namespace spelling;
        Range range(file,encode);
        std::vector<unsigned> positions;
        for (unsigned i=0;i<length;++i) {
            if (base[i]>=n) throw std::runtime_error("invalid base");
            if (extras[base[i]]) positions.push_back(i);
        }
        Forms model(base,groups,length,std::min(memory,22),rate);
        for (size_t k=0;k<positions.size();k+=span) {
            const size_t end=std::min(positions.size(),k+span);
            const size_t mid=(k+end)/2;
            unsigned pos=positions[mid];
            View v{pos,positions[end-1]-positions[k],0,0,0,span,false};
            int one=model.score(v,0);
            auto& flag=flags[k/span];
            flag=range.code(UNIT-one,encode?int(flag):0);
            model.update(pos,0,flag,one);
        }
        range.end();
    } catch (...) {
        fclose(file);
        return -3;
    }
    return fclose(file);
}
