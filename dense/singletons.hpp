// A long suffix often has only one continuation. Keep a single compact
// record for the entire unary path until a second symbol is observed.
// The decoder applies the same admission rule using only already decoded IDs.
struct UnaryPaths {
    struct Sole {
        uint32_t tag=0, last=0;
        uint16_t id=0, n=0;
        Cell cell(int direction) const {
            Cell x{};
            if (!n || !direction) return x;
            x.last=last;
            x.bit=direction>0;
            x.count[x.bit]=n;
            x.run=x.adapt[x.bit]=std::min<unsigned>(255,n);
            return x;
        }
    };
    struct Access {
        Sole value;
        uint32_t bucket;
        bool path;
        Cell current;
    };
    std::vector<Sole> data;
    Access selected[MAPS]{};
    uint32_t mask;
    void init(unsigned memory) {
        mask=(1u<<std::min(28u,memory-2))-1;
        data.resize(mask+1ull);
    }
    bool find(int i, uint64_t key) {
        auto& s=selected[i];
        auto h=scramble(key);
        s.bucket=(h&mask)&~3u;
        auto tag=uint32_t(h>>32)|1;
        for (uint32_t j=s.bucket;j<s.bucket+4;++j) {
            if (data[j].tag==tag && data[j].n) {
                s.value=data[j];
                return s.path=true;
            }
        }
        s.value={tag,0,0,0};
        return s.path=false;
    }
    bool store(int i,int id,uint32_t t) {
        auto& s=selected[i];
        Sole* dest=&data[s.bucket];
        for (uint32_t j=s.bucket;j<s.bucket+4;++j) {
            if (data[j].tag==s.value.tag) {
                dest=&data[j];
                break;
            }
            if (data[j].last<dest->last) dest=&data[j];
        }
        if (s.value.n && s.value.id!=id) {
            if (dest->tag==s.value.tag) *dest={};
            return false;
        }
        *dest=s.value;
        dest->n=std::min(65535,dest->n+1);
        dest->last=t;
        dest->id=id;
        return true;
    }
};
