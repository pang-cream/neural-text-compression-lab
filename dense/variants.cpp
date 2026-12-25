// Encode original spellings conditioned on an already available sequence
// of canonical symbols. No script dictionary is consulted by the decoder.
#include "range.hpp"
#include <string>

namespace {
constexpr int TAPS=24, MODEL=TAPS*3+8, EXP=7;
struct alignas(64) Direction { float w[MODEL]; };
struct Style {
    uint32_t past=0, repeat=0, position=0;
    uint32_t recent[6]{};
    uint32_t prev=0;
};

class Variants {
    Range& coder;
    const uint16_t* data;
    unsigned length;
    std::vector<Direction> weights;
    std::vector<Cell> counts;
    std::array<Style,16> histories{};
    float gain[65536];
    float value[MODEL]{};
    inline unsigned get(int64_t pos) const {
        return uint64_t(pos)<length ? data[pos]+1u : 0;
    }
public:
    Variants(Range& codec, const uint16_t* base, unsigned size, unsigned memory)
      :coder(codec),data(base),length(size),weights(24576),counts(1u<<memory) {
        for (int i=0; i<65536; ++i) gain[i]=.25f*std::log(i+.125);
    }
    int bit(unsigned pos, unsigned group, int actual, bool forecast=false) {
        Style& h=histories[group];
        const auto c=get(pos), left=get(int64_t(pos)-1), right=get(pos+1);
        const unsigned gap=std::min(15u,log2floor(pos+1-h.position));
        const unsigned run=std::min(15u,log2floor(h.repeat+1));
        const int prev=h.past&1;
        const unsigned bucket=c<12000?c:12000;
        // The center can be disambiguated by the next word because the entire
        // canonical stream is known before this separate side stream starts.
        const uint64_t pair=(uint64_t(left)<<16)|right;
        uint64_t full=uint64_t(c)<<32 | pair;
        const uint64_t lc=uint64_t(left)<<16 | c, rc=uint64_t(right)<<16 | c;
        uint64_t l2=(uint64_t(get(int64_t(pos)-2))<<32)|lc;
        uint64_t r2=(uint64_t(get(pos+2))<<32)|rc;
        uint64_t keys[TAPS] = {
            0, h.past&1, h.past&7, h.past&255, (h.past&15)*16+gap,
            c, lc, rc, full, l2, r2, pair,
            left, right, uint64_t(c)*2+prev, lc*2+prev, rc*2+prev,
            uint64_t(h.prev)<<16 | c, (c<<8)+(h.past&255),
            c*32+gap*2+prev, uint64_t(h.prev)*2+prev,
            ((l2<<16)^right), ((r2<<16)^left),
            scramble(l2)^r2
        };
        Cell* pointers[TAPS];
        Cell blank{};
        const int sign=prev?1:-1;
        value[0]=1;
        value[1]=sign;
        value[2]=sign*gain[std::min(65535u,h.repeat)];
        value[3]=sign*(gap*.25f);
        for (int i=0;i<4;++i)
            value[4+i]=h.recent[i+1]?float((h.past>>(i+1))&1)*2-1:0;
        int highest=0;
        for (unsigned j=0;j<TAPS;++j) {
            uint64_t hash=scramble(keys[j] ^ (uint64_t(group*TAPS+j+1)*0x9e3779b97f4a7c15ULL));
            auto* a=pointers[j]=&counts[hash&(counts.size()-1)];
            auto tag=uint32_t(hash>>32)|1;
            if (a->tag!=tag) {
                if (forecast) a=&blank;
                else { *a={}; a->tag=tag; }
            }
            int k=8+3*j;
            value[k]=gain[a->count[1]]-gain[a->count[0]];
            value[k+1]=gain[a->adapt[1]]-gain[a->adapt[0]];
            value[k+2]=a->last ? (a->bit?1:-1)*(pos+1-a->last<1024?1.f:.2f) : 0;
            if (a->last && j>=5 && j<=10) highest=j-4;
        }
        uint32_t idx[EXP]={group,
            16+bucket,
            12100+group*32+run*2+prev,
            12700+group*32+gap*2+prev,
            13300+group*256+(h.past&255),
            17400+group*128+highest*16+gap,
            19500+group*256+std::min(15u,log2floor(c))*16+run};
        const float rates[EXP]={.00035f,.003f,.0009f,.0009f,.0015f,.0012f,.0015f};
        float z=0;
        for (int i=0;i<EXP;++i) {
            float s=0;
            for (int k=0;k<MODEL;++k) s+=value[k]*weights[idx[i]].w[k];
            z+=s;
        }
        int one=std::clamp(int(UNIT/(1+std::exp(double(-z)))+.5),1,UNIT-1);
        if (forecast) return one;
        int b=coder.code(UNIT-one,actual);
        float err=b-one*(1.f/UNIT);
        for (int i=0;i<EXP;++i) {
            float d=rates[i]*err;
            for (int k=0;k<MODEL;++k) weights[idx[i]].w[k]+=d*value[k];
        }
        for (auto cell:pointers) cell->add(b,pos+1);
        h.repeat=prev==b?h.repeat+1:1;
        h.past=(h.past<<1)|b;
        h.prev=c;
        h.position=pos+1;
        for (int i=5;i>0;--i) h.recent[i]=h.recent[i-1];
        h.recent[0]=pos+1;
        return b;
    }
    unsigned predict(uint32_t pos,unsigned k,unsigned type) {
        // Evaluate every spelling using the canonical neighbours and previous
        // spelling decisions only. Reading a candidate must not update a table.
        double best=-1., tail=1.;
        unsigned label=0;
        for (unsigned j=0;j<k;++j) {
            auto next=bit(pos,std::min(j,7u)*2+type,0,true)*(1./UNIT);
            auto p=tail*(1.-next);
            if (p>best) { best=p; label=j; }
            tail*=next;
        }
        return tail>best ? k : label;
    }
};
}

extern "C" int brg_variants_eval(const char* path, int encode, const uint16_t* base, uint32_t length,
                            const uint8_t* extras, const uint8_t* groups, uint32_t n,
                            uint8_t* variants, int memory, uint8_t* guesses) {
    if (memory<15 || memory>25 || !length || !n) return -1;
    FILE* file=fopen(path,encode?"wb":"rb");
    if (!file) return -2;
    try {
        Range range(file,encode);
        Variants model(range,base,length,memory);
        for (uint32_t i=0;i<length;++i) {
            unsigned c=base[i];
            if (c>=n || groups[c]>1 || (encode && variants[i]>extras[c]))
                throw std::runtime_error("bad variant id");
            if (guesses) guesses[i]=extras[c] ? model.predict(i,extras[c],groups[c]) : 0;
            unsigned level=0;
            while (level<extras[c]) {
                unsigned g=std::min(level,7u)*2+groups[c];
                if (!model.bit(i,g,encode && variants[i]>level)) break;
                ++level;
            }
            variants[i]=level;
        }
        range.end();
    } catch (...) {
        fclose(file); return -3;
    }
    return fclose(file);
}

extern "C" int brg_variants(const char* path, int encode, const uint16_t* base, uint32_t length,
                            const uint8_t* extras, const uint8_t* groups, uint32_t n,
                            uint8_t* variants, int memory) {
    return brg_variants_eval(path,encode,base,length,extras,groups,n,variants,memory,nullptr);
}
