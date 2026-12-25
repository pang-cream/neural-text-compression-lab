// Reconstruct type-level next-symbol priors independently of the prefix tree.
// Each prior redistributes observed mass *within* a type by the same global
// token frequencies. A type can occupy disjoint parts of the vocabulary.
#pragma once
struct CategoryMix {
    static constexpr int M=16,N=16;
    struct alignas(64) Hist {
        uint32_t freq[N]{};
    };
    struct Cell {
        uint32_t tag=0;
        uint16_t freq[N]{};
        uint32_t n=0;
        void inc(unsigned key) {
            if(n>=65535) {
                n=0;
                for(auto& c:freq) {
                    c=(c+1)/2;
                    n+=c;
                }
            }
            ++freq[key];
            ++n;
        }
    };
    std::vector<Hist> counts;
    std::vector<Cell> table;
    Cell* slots[M]{};
    alignas(64) float factor[M][N]{};
    uint32_t mask=0,width=0;
    uint16_t type[8192]{};
    uint16_t present[16384]{};
    void init(const Config& cfg,const Fields& fields) {
        width=1u<<cfg.depth;
        mask=(1u<<std::clamp(cfg.memory-4,15,22))-1;
        table.resize(mask+1);
        counts.resize(2*width);
        for(unsigned i=0;i<width;++i) {
            const unsigned c=fields.categories[i];
            type[i]=c;
            for(unsigned j=i+width;j;j>>=1) {
                ++counts[j].freq[c];
                present[j]|=uint16_t(1u<<c);
            }
        }
    }
    void begin(int lane,const Fields& fields,const std::array<uint16_t,16>& h) {
        const auto& s=fields.lanes[lane];
        // Store per-type counts for coarser contexts only. The actual ID
        // is observed after every bit of its code has been decoded.
        const uint64_t bits=s.classes;
        uint64_t dist=std::min(s.gap,31u),run=std::min(s.run,31u);
        uint64_t ctx=uint64_t(h[1])*8192+h[0];
        uint64_t shapes=(s.groups&0x3fff);
        uint64_t keys[M]={
            bits&255,bits&0xffff,bits&0xffffff,bits&0xffffffffffULL,
            ((bits&255)*32+dist)*32+run,((bits&0xffff)*32+run),((bits&65535)*32+dist),
            h[0],(bits&0xffff)*8192+h[0],ctx,
            (bits&0xffff)*67108864+ctx,shapes,(s.groups&0x1fffff)*256+(bits&255),
            uint64_t(h[0])*32+dist,uint64_t(h[1])*16+(bits&15),
            uint64_t(s.before_number)*512+(bits&15)*32+std::min(s.numbers,31u)};
        alignas(64) float inv[N];
        for(int c=0;c<N;++c) inv[c]=1.f/(counts[1].freq[c]+.125f);
        for(int i=0;i<M;++i) {
            auto hash=scramble(keys[i]^uint64_t(i+1)*0xf43558f5bc458199ULL);
            unsigned tag=unsigned(hash>>32)|1u;
            auto& row=table[hash&mask];
            if(row.tag!=tag) {row={};row.tag=tag;}
            slots[i]=&row;
            for(int c=0;c<N;++c) factor[i][c]=(row.freq[c]+.08f)*inv[c];
        }
    }
    void features(int node,const float* gain,float* x) {
        std::fill_n(x,32,0.f);
        if((present[node]&(present[node]-1))==0) return;
        auto& a=counts[node*2];
        auto& b=counts[node*2+1];
        alignas(64) float l[N],r[N];
        float all_l=0,all_r=0;
        for(int c=0;c<N;++c) {
            l[c]=a.freq[c];
            r[c]=b.freq[c];
            all_l+=l[c]; all_r+=r[c];
        }
        const float base=Continuations::odds(all_l,all_r,gain);
        for(int i=0;i<M;++i) if(slots[i]->n) {
            float u=Blend::dot<N>(l,factor[i]),v=Blend::dot<N>(r,factor[i]);
            auto y=Continuations::odds(u,v,gain);
            x[2*i]=y-base;
            x[2*i+1]=slots[i]->n<12?y-base:0;
        }
    }
    void finish(unsigned id) {
        unsigned c=type[id];
        for(auto* p:slots) p->inc(c);
        for(unsigned i=width+id;i;i>>=1) ++counts[i].freq[c];
    }
};
