// Token-level interpolated n-gram distributions for a bitwise range coder.
// A compressed binary trie represents distinct successors of each context.
// Every leaf is also the root of the next longer context. No string hashes or
// corpus-dependent constants are needed. insert() runs only after decoding.
#pragma once
struct Continuations {
    static constexpr unsigned ORDERS=6, SHIFT=16, BLOCK=1u<<SHIFT;
    struct Node {
        // At a leaf link[0] is the root of its successor tree. At an internal
        // node the two links partition the symbols at the indicated bit.
        uint32_t link[2]{}, tokens=0, extensions=0, types=0;
        uint16_t sample=0, split=0;
        void add(bool new_left, bool new_type) {
            ++tokens;
            extensions+=new_left;
            types+=new_type;
        }
    };
    struct State {
        uint32_t cursor=0, left=0, right=0;
        // Interpolation coefficients of four smoothers for this entire token.
        float kn=0, from_kn=0, abs=0, from_abs=0, wb=0, from_wb=0;
        float seen=0, from_seen=0, count=0;
        void init(uint32_t index,const Node& root) {
            cursor=index;
            float n=root.tokens, d=root.types, k=root.extensions;
            kn=1.f/(k+.1f);
            from_kn=(.76f*d+.1f)*kn;
            abs=1.f/(n+.1f);
            from_abs=(.79f*d+.1f)*abs;
            wb=1.f/(n+d+.25f);
            from_wb=(d+.25f)*wb;
            float discount=.5f+.8f*d;
            seen=1.f/(n-.45f*d+discount);
            from_seen=discount*seen;
            count=n;
        }
    };
    struct Tail { uint32_t context[ORDERS]{1}; };
    std::vector<Tail> tails;
    std::vector<std::unique_ptr<Node[]>> pages;
    uint32_t used=0, limit=0;
    State state[ORDERS]{};
    unsigned lane=0, levels=0;
    inline Node& at(uint32_t p) { return pages[p>>SHIFT][p&(BLOCK-1)]; }
    uint32_t append(const Node& n) {
        if ((used>>SHIFT)>=pages.size()) pages.emplace_back(new Node[BLOCK]());
        at(used)=n;
        return used++;
    }
    void reset() {
        used=0;
        append({}); // missing branch
        append({}); // empty context
        for(auto& tail:tails) tail=Tail{};
    }
    void init(const Config& cfg) {
        tails.resize(cfg.lanes);
        limit=1u<<std::clamp(cfg.memory+1,16,29);
        reset();
    }
    uint32_t insert(uint32_t& root, uint16_t id, bool new_left, bool& novel) {
        // This can split a compressed edge. Update all traversed ancestors
        // exactly once, when the novelty of this continuation is known.
        uint32_t chain[16];
        int depth=0;
        uint32_t* edge=&root;
        uint32_t result;
        for (;;) {
            uint32_t i=*edge;
            auto& cur=at(i);
            unsigned diff=cur.sample^id;
            if (!i || (diff && diff>=2u*cur.split)) {
                novel=true;
                Node n;
                n.sample=id;
                n.add(true,true);
                result=append(n);
                if (!i) *edge=result;
                else {
                    Node joint=cur;
                    joint.split=uint16_t(1u<<log2floor(diff));
                    unsigned which=bool(id&joint.split);
                    joint.link[which]=result;
                    joint.link[1-which]=i;
                    joint.add(true,true);
                    *edge=append(joint);
                }
                break;
            }
            if (!cur.split) {
                novel=false;
                cur.add(new_left,false);
                result=i;
                break;
            }
            chain[depth++]=i;
            edge=&cur.link[bool(id&cur.split)];
        }
        for (int j=0;j<depth;++j) at(chain[j]).add(novel||new_left,novel);
        return result;
    }
    void begin(int index) {
        lane=index;
        const auto& past=tails[lane];
        levels=0;
        for(unsigned i=0;i<ORDERS && past.context[i];++i) {
            auto root=at(past.context[i]).link[0];
            if (!root) break;
            state[i].init(root,at(root));
            ++levels;
        }
    }
    static float odds(float a,float b,const float* logtab) {
        int q=std::clamp(int(32768.f*(b/(a+b+1.e-32f))+.5f),0,32768);
        return logtab[q]-logtab[32768-q];
    }
    void features(unsigned shift,const float* logtab,float* x) {
        // p[0] and p[1] are the masses of the two child intervals under
        // each lower-order distribution, not separately normalized logits.
        const unsigned bit=1u<<shift;
        float kn[2]{float(bit),float(bit)}, wb[2]{}, abs[2]{}, seen[2]{};
        float strength=0;
        unsigned active=0;
        std::fill_n(x,48,0.f);
        for(unsigned i=0;i<levels;++i) {
            auto& s=state[i];
            const auto& c=at(s.cursor);
            if (c.split==bit) {
                s.left=c.link[0]; s.right=c.link[1];
            } else {
                s.left=(c.sample&bit)?0:s.cursor;
                s.right=(c.sample&bit)?s.cursor:0;
            }
            if (!i) {
                const auto& a=at(s.left);
                const auto& b=at(s.right);
                float e=bit*.001f;
                float uk=1.f/(c_total_ext+initial);
                float uw=1.f/(c_total+initial);
                kn[0]=(a.extensions+e)*uk; kn[1]=(b.extensions+e)*uk;
                wb[0]=abs[0]=seen[0]=(a.tokens+e)*uw;
                wb[1]=abs[1]=seen[1]=(b.tokens+e)*uw;
                x[0]=odds(kn[0],kn[1],logtab);
                x[1]=odds(wb[0],wb[1],logtab);
                continue;
            }
            const Node* pair[]={&at(s.left),&at(s.right)};
            float raw[2], posterior[2];
            for(int b=0;b<2;++b) {
                float n=pair[b]->tokens, d=pair[b]->types;
                raw[b]=(n-.79f*d)*s.abs + s.from_abs*kn[b];
                kn[b]=(pair[b]->extensions-.76f*d)*s.kn + s.from_kn*kn[b];
                wb[b]=n*s.wb + s.from_wb*wb[b];
                abs[b]=(n-.79f*d)*s.abs + s.from_abs*abs[b];
                seen[b]=(n-.45f*d)*s.seen + s.from_seen*seen[b];
                posterior[b]=n*s.wb;
            }
            auto z=x+4+(i-1)*8;
            z[0]=odds(raw[0],raw[1],logtab);
            z[1]=odds(wb[0],wb[1],logtab);
            z[2]=odds(abs[0],abs[1],logtab);
            z[3]=odds(seen[0],seen[1],logtab);
            z[4]=odds(kn[0],kn[1],logtab);
            float reliability=(posterior[0]+posterior[1])/(wb[0]+wb[1]+1.e-32f);
            z[5]=z[0]*reliability;
            z[6]=reliability;
            z[7]=z[1]*(s.count<4.f);
            if (s.cursor) {
                strength=reliability;
                active=i;
            }
        }
        if(levels>1) {
            x[2]=active*.25f;
            x[3]=strength;
            auto z=x+4+(levels-2)*8;
            x[44]=z[0]; x[45]=z[1];
            x[46]=z[0]-z[1]; x[47]=z[0]*(1.f-strength);
        }
    }
    float c_total=0,c_total_ext=0,initial=0;
    void start(int index,int alphabet) {
        begin(index);
        const auto& root=at(at(1).link[0]);
        c_total=root.tokens;
        c_total_ext=root.extensions;
        initial=alphabet*.001f;
    }
    void observe(int b) {
        for(unsigned i=0;i<levels;++i)
            state[i].cursor=b ? state[i].right : state[i].left;
    }
    void finish(uint16_t id) {
        if (used+2*ORDERS>=limit) reset();
        auto& tail=tails[lane];
        bool novel=false;
        for(int i=ORDERS-1;i>=0;--i) {
            if (!tail.context[i]) continue;
            auto& tree=at(tail.context[i]).link[0];
            bool unique=novel;
            uint32_t leaf=insert(tree,id,unique,novel);
            if (i+1<int(ORDERS)) tail.context[i+1]=leaf;
        }
    }
};
