// Entropy coding of small permutations and quantized weight symbols.
// All counts start empty. No corpus frequencies are compiled into the decoder.
#include "range.hpp"
#include <vector>

namespace {
struct Frequencies {
    uint32_t e[2]{};
    int estimate(int prior, int support) const {
        auto total=e[0]+e[1]+support;
        return ((uint64_t)e[0]*UNIT+prior*support+total/2)/total;
    }
    void add(int b, unsigned limit=65536) {
        ++e[b];
        if (e[0]+e[1]>=limit) {
            e[0]>>=1;
            e[1]>>=1;
        }
    }
};

// Remaining element ranks, initially all elements 0..N-1 are present.
struct Fenwick {
    std::vector<int> tree;
    explicit Fenwick(int n):tree(n+1) {
        for (int i=1;i<=n;++i) tree[i]=i&-i;
    }
    int prefix(int end) const {
        int count=0;
        for (int i=end;i>0;i-=i&-i) count+=tree[i];
        return count;
    }
    int at(int rank) const {
        int index=0;
        for (int jump=32768;jump;jump>>=1) {
            int next=index+jump;
            if (next<(int)tree.size() && tree[next]<=rank) {
                rank-=tree[next];
                index=next;
            }
        }
        return index;
    }
    void remove(int index) {
        for (int i=index+1;i<(int)tree.size();i+=i&-i) --tree[i];
    }
};

void permutation(Range& coder,uint16_t* data,int n,int mode) {
    Fenwick available(n);
    std::vector<Frequencies> model((mode?17:1)*4096);
    int start=0;
    for (int i=0;i<n;++i) {
        int off=0;
        if (coder.writing) {
            if (data[i]>=n || available.prefix(data[i]+1)==available.prefix(data[i]))
                throw std::runtime_error("invalid permutation");
            off=(available.prefix(data[i])+n-i-start)%(n-i);
        }
        int lo=0, hi=n-i;
        unsigned node=1;
        auto* local=mode ? &model[(1+(i*16)/n)*4096] : nullptr;
        while (hi>lo+1) {
            int mid=(lo+hi)/2;
            int p=((mid-lo)*UNIT+(hi-lo)/2)/(hi-lo);
            if (mode) {
                p=model[node].estimate(p,8);
                p=local[node].estimate(p,12);
            }
            int bit=coder.code(std::clamp(p,1,UNIT-1),off>=mid);
            if (mode) {
                model[node].add(bit);
                local[node].add(bit,2048);
            }
            if (bit) lo=mid;
            else hi=mid;
            node=(node*2+bit)&4095;
        }
        int rank=(start+lo)%(n-i);
        int id=available.at(rank);
        if (id>=n || (coder.writing && id!=data[i])) throw std::runtime_error("bad permutation rank");
        data[i]=id;
        available.remove(id);
        start=mode==1?rank:0;
    }
}

// Losslessly code a stream of signed INT4..INT8 values. The model follows
// shifts of scale or sparsity between tensors without transmitting a table.
void weights(Range& coder,uint8_t* data,int n,int mode) {
    Frequencies global[256]{}, recent[256]{}, conditioned[16][256]{};
    unsigned power=0;
    for (int i=0;i<n;++i) {
        int val=int(int8_t(data[i]));
        unsigned symbol=val<0?-2*val-1:val*2;
        unsigned node=1;
        auto* local=conditioned[std::min(15u,power>>8)];
        for (int j=7;j>=0;--j) {
            int p=global[node].estimate(UNIT/2,2);
            if (mode) p=recent[node].estimate(p,16);
            if (mode==2) p=local[node].estimate(p,64);
            int bit=coder.code(std::clamp(p,1,UNIT-1),(symbol>>j)&1);
            global[node].add(bit);
            recent[node].add(bit,4096);
            local[node].add(bit,4096);
            node=node*2+bit;
        }
        symbol=node-256;
        power=power-(power>>5)+symbol;
        data[i]=uint8_t(symbol&1 ? -int((symbol+1)/2) : int(symbol/2));
    }
}
}

extern "C" int brg_catalog(const char* path, int encode, void* values, int n, int is_weight, int mode) {
    if (!values || n<1 || mode<0 || mode>2 || (!is_weight && n>65535)) return -1;
    auto* file=std::fopen(path,encode?"wb":"rb");
    if (!file) return -2;
    try {
        Range coder(file,encode);
        if (is_weight) weights(coder,static_cast<uint8_t*>(values),n,mode);
        else permutation(coder,static_cast<uint16_t*>(values),n,mode);
        coder.end();
    } catch (...) {
        std::fclose(file);
        return -3;
    }
    return std::fclose(file);
}
