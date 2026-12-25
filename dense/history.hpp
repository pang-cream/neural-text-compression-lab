// Conditional suffix distributions for a binary path through the token tree.
// A context with only one historical successor must still be able to escape
// to the shorter order. After each real bit the fallback mass is conditioned
// on the part of this token that has already been coded.
struct SuffixMass {
    static constexpr int order[8] = {0,2,3,4,5,12,6,13};
    float fallback[8]{}, prefix[8]{}, child[8][2]{};
    void features(int step, Cell* const* active, const float* gain, float* x) {
        float a = 1.f, b = 1.f;
        for (int i=0;i<8;++i) {
            auto c = active[order[i]];
            const unsigned n0=c->count[0], n1=c->count[1], n=n0+n1;
            if (!step) {
                prefix[i]=1;
                fallback[i] = i ? 1.6f*std::sqrt(float(n+1)*std::sqrt(float(n+1))) : 0.125f;
            }
            float left = n0 + fallback[i]*a, right = n1 + fallback[i]*b;
            float scale = prefix[i] / std::max(left+right,1.e-25f);
            a = std::max(left*scale,1.e-24f);
            b = std::max(right*scale,1.e-24f);
            child[i][0] = a;
            child[i][1] = b;
            int p = std::clamp(int(32768.f*(b/(a+b))+.5f),0,32768);
            float ratio = gain[p]-gain[32768-p];
            x[2*i] = ratio;
            x[2*i+1] = (n && n<=4) ? ratio : 0.f;
        }
    }
    void update(int bit) {
        for (int i=0;i<8;++i) prefix[i]=child[i][bit];
    }
};

// Look up earlier occurrences of a suffix in this lane and in all lanes.
// Each candidate's continuation is an already decoded symbol. Votes are
// narrowed only by the actual prefix after that prefix passed the coder.
struct History {
    struct Entry { uint32_t by_prev, by_pair; uint16_t symbol; };
    struct Candidate {
        uint16_t symbol;
        uint8_t length, local;
        uint16_t weight, decay;
    };
    static constexpr int LOCAL=32, GLOBAL=64;
    std::vector<Entry> ring;
    std::vector<uint32_t> last, pair;
    uint32_t mask=0, pair_mask=0, time=0, lanes=0, size=0;
    Candidate candidates[LOCAL+GLOBAL]{};
    unsigned count=0, longest=0, local_max=0;
    void init(const Config& cfg) {
        size=1u<<cfg.depth;
        lanes=cfg.lanes;
        mask=(1u<<std::min(23,cfg.memory-2))-1;
        pair_mask=(1u<<std::min(24,cfg.memory-2))-1;
        ring.resize(mask+1);
        last.resize(size*lanes);
        pair.resize(pair_mask+1);
    }
    void collect(uint32_t at, int num, bool local) {
        // Last local symbol and previous global digram chains.
        while (at && time-at<=mask && num-- > 0) {
            const auto& e=ring[at & mask];
            unsigned len=0;
            auto a=at, b=time;
            while (len<40 && a>lanes && time-a+lanes<=mask) {
                a-=lanes;
                b-=lanes;
                if (ring[a & mask].symbol!=ring[b & mask].symbol) break;
                ++len;
            }
            if (len>=unsigned(local ? 1:2)) {
                auto& c=candidates[count++];
                c.symbol=e.symbol;
                c.length=len;
                c.local=local;
                c.weight=1u<<std::min(len-1,11u);
                c.decay=std::max(1u,256u/(1u+((time-at)/lanes)/96u));
                if (local) local_max=std::max(local_max,len);
                longest=std::max(longest,len);
            }
            at=local?e.by_prev:e.by_pair;
        }
    }
    void begin(uint32_t now, uint32_t lane, uint16_t prev, uint16_t older) {
        time=now;
        count=longest=local_max=0;
        auto& e=ring[now & mask];
        e.by_prev=e.by_pair=0;
        if (time>lanes) {
            auto& ptr=last[lane*size+prev];
            e.by_prev=ptr;
            collect(ptr,LOCAL,true);
            ptr=time;
        }
        if (time>2*lanes) {
            auto& ptr=pair[scramble(uint64_t(prev)*size+older) & pair_mask];
            e.by_pair=ptr;
            collect(ptr,GLOBAL,false);
            ptr=time;
        }
    }
    void features(int shift, const float* gain, float* x) const {
        unsigned votes[2][8]{};
        for (unsigned i=0;i<count;++i) {
            const auto& c=candidates[i];
            auto* f=votes[(c.symbol>>shift)&1];
            if (c.local) {
                ++f[0];
                f[1]+=c.decay;
                f[2]+=c.length==local_max;
                f[3]+=c.weight;
            } else {
                ++f[4];
                f[5]+=c.length>=3;
                f[6]+=c.weight;
            }
            f[7]+=c.length==longest;
        }
        for (int j=0;j<8;++j) {
            auto a=std::min(votes[0][j],65535u);
            auto b=std::min(votes[1][j],65535u);
            x[2*j]=gain[b]-gain[a];
            x[2*j+1]=(a==0)-(b==0);
        }
    }
    void update(int shift, int bit) {
        if (!shift) return;  // symbol is assigned in finish()
        unsigned pos=0;
        for (unsigned i=0;i<count;++i) {
            const auto c=candidates[i];
            if (((c.symbol>>shift)&1)==bit) candidates[pos++]=c;
        }
        count=pos;
    }
    void finish(uint16_t id) { ring[time & mask].symbol=id; }
};
