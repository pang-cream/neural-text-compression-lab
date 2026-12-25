// Exact counts in several causal windows of each independent stream.
// Every window is rebuilt from previous decoded symbols.
struct Windows {
    struct Pair { uint16_t n[2]; };
    static constexpr int spans[4]={32,256,2048,16384};
    int alphabet;
    std::vector<uint16_t> history;
    std::vector<Pair> trees;
    void init(int size, int lanes) {
        alphabet=size;
        history.resize(size_t(lanes)*16384);
        trees.resize(size_t(lanes)*4*alphabet);
    }
    void edit(Pair* tree, unsigned id, int sign) {
        for (unsigned i=unsigned(alphabet)+id; i>1; i>>=1)
            tree[i>>1].n[i&1]+=sign;
    }
    void advance(int lane, unsigned t, unsigned value) {
        auto* row=history.data()+size_t(lane)*16384;
        auto* base=trees.data()+size_t(lane)*4*alphabet;
        for (int k=0;k<4;++k) {
            unsigned span=spans[k];
            if (t>=span) edit(base+k*alphabet,row[(t-span)&16383],-1);
            edit(base+k*alphabet,value,1);
        }
        row[t&16383]=value;
    }
    void features(int lane,int node,float* x,const float* logtab,float global) const {
        auto* base=trees.data()+size_t(lane)*4*alphabet;
        for (int k=0;k<4;++k) {
            auto c=base[alphabet*k+node];
            int n=c.n[0]+c.n[1];
            float llr=logtab[c.n[1]]-logtab[c.n[0]];
            x[k*4]=llr;
            x[k*4+1]=n ? global : 0;
            x[k*4+2]=(c.n[0]==0)-(c.n[1]==0);
            x[k*4+3]=n>3?llr:0;
        }
    }
};
