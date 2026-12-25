// Bits-back rANS for two conditional prefix trees over the same alphabet.
// Encode in reverse: pop the tree label with its posterior, push the symbol
// on that tree, then push the label with its prior. The decoder does the
// inverse, evaluating the other tree on the newly recovered symbol before
// returning the label's bits. Both predictions condition only on past IDs.
#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <vector>

namespace back {
constexpr uint32_t UNIT=32768, GROUP=262144;
constexpr uint64_t L=1ull<<39;
constexpr uint64_t START=L+0x795bd4c31ull;
inline void require(bool test,const char* message) {
    if (!test) throw std::runtime_error(message);
}
using Bytes=std::vector<uint8_t>;
struct Rans {
    uint64_t state=START;
    // A deterministic reservoir is stored in the payload when unused.
    // No external random seed or remembered state is required.
    static Bytes seed() {
        Bytes result(16);
        for (unsigned i=0;i<16;++i) result[i]=uint8_t(103+i*79);
        return result;
    }
    Bytes stack=seed();
    inline void advance(unsigned offset,unsigned freq) {
        unsigned slot=state&(UNIT-1);
        state=(state>>15)*freq+slot-offset;
        while (state<L) {
            require(!stack.empty(),"rANS stack underflow");
            state=(state<<8)|stack.back();
            stack.pop_back();
        }
    }
    inline unsigned pop(unsigned zero) {
        unsigned bit=(state&(UNIT-1))>=zero;
        advance(bit?zero:0,bit?UNIT-zero:zero);
        return bit;
    }
    inline void emit(unsigned offset,unsigned freq) {
        uint64_t limit=freq*((L>>15)<<8);
        while (state>=limit) {
            stack.push_back(uint8_t(state));
            state>>=8;
        }
        state=(state/freq<<15)+state%freq+offset;
    }
    inline void push(unsigned bit,unsigned zero) {
        emit(bit?zero:0,bit?UNIT-zero:zero);
    }
    void write(FILE* f) const {
        require(std::fwrite(&state,8,1,f)==1 &&
                std::fwrite(stack.data(),1,stack.size(),f)==stack.size(),"rANS write failure");
    }
    void read(FILE* f,size_t total) {
        require(total>=8 && std::fread(&state,8,1,f)==1 && state>=L && state<(L<<8),
                "invalid rANS state");
        stack.resize(total-8);
        require(std::fread(stack.data(),1,stack.size(),f)==stack.size(),"truncated rANS stream");
    }
    void check() const {
        require(state==START && stack==seed(),"unconsumed rANS data or inconsistent probabilities");
    }
};

struct Mass {
    double a,b;
    unsigned posterior(unsigned p) const {
        double x=a*p;
        double y=b*(UNIT-p);
        return std::clamp(int(UNIT*x/(x+y)+.5),1,int(UNIT)-1);
    }
    double mix(unsigned p) const {return (a*p+b*(UNIT-p))*(1./UNIT);}
};
inline unsigned prior(uint8_t index) {return 64u+128u*index;}

// The encoder spends one byte per group on the prior. Find the maximum of
// the concave mixture likelihood on a regular grid, then check its neighbour.
inline uint8_t choose(const Mass* rows, unsigned n) {
    int l=0, r=255;
    while (r-l>1) {
        int mid=(l+r)/2;
        double derivative=0;
        unsigned p=prior(mid);
        for(unsigned i=0;i<n;++i) derivative+=(rows[i].a-rows[i].b)/rows[i].mix(p);
        if(derivative>0) l=mid; else r=mid;
    }
    double gain=0;
    for(unsigned i=0;i<n;++i) gain+=std::log(rows[i].mix(prior(r))/rows[i].mix(prior(l)));
    return gain>0?r:l;
}

struct Path {
    uint16_t id=0, prob[13]{};
    double mass(int depth) const {
        double result=1;
        for(int i=0;i<depth;++i) {
            int bit=(id>>(depth-1-i))&1;
            result*=(bit ? UNIT-prob[i] : prob[i])*(1./UNIT);
        }
        return result;
    }
    void push(Rans& coder,int depth) const {
        for(int i=depth-1;i>=0;--i) coder.push((id>>(depth-1-i))&1,prob[i]);
    }
    void verify(Rans& coder,int depth) const {
        unsigned got=0;
        for(int i=0;i<depth;++i) got=(got<<1)|coder.pop(prob[i]);
        require(got==id,"failed to invert bits-back selection");
    }
};
static_assert(sizeof(Path)==28);
}
