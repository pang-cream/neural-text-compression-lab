// Typed and separator-aware contexts. The type of an ID comes from the
// already transmitted codepoint catalog, even when a GPU supplies a prior.
// A long-tail suffix is a binary symbol, never treated as its alias character.
#pragma once
struct Fields {
    static constexpr unsigned NF=16;
    struct Lane {
        uint64_t groups=0, classes=0, reduced=0, words=0;
        uint32_t gap=0, run=0, numbers=0, words_since=0;
        uint16_t anchor=0, before_number=0, prior=0;
        uint16_t first=0, second=0;
        bool suffix=false;
    };
    std::vector<Lane> lanes;
    std::vector<uint8_t> categories;
    std::vector<Cell> cells;
    Cell* row[NF]{};
    uint64_t pattern[NF]{};
    uint32_t mask=0;
    int lane=0, kind=0, alphabet=0, cut=0;
    unsigned stream=0, current=0;
    uint32_t group() const {return kind;}
    uint32_t run() const {return std::min(15u,lanes[lane].run);}
    uint32_t distance() const {return std::min(15u,lanes[lane].gap);}
    void init(const Config& cfg) {
        lanes.resize(cfg.lanes);
        alphabet=1<<cfg.depth;
        cut=alphabet-(alphabet==256?128:64);
        categories.resize(alphabet);
        auto name=std::getenv("BRG_DIRECT_CLASSES");
        if (!name) throw std::runtime_error("missing reconstructed vocabulary classes");
        FILE *data=std::fopen(name,"rb");
        if (!data) throw std::runtime_error("cannot open reconstructed vocabulary classes");
        size_t read=std::fread(categories.data(),1,alphabet,data);
        bool end=std::getc(data)==EOF;
        std::fclose(data);
        if (read!=categories.size() || !end || *std::max_element(categories.begin(),categories.end())>15)
            throw std::runtime_error("invalid vocabulary classes");
        mask=(1u<<std::clamp(cfg.memory-1,16,26))-1;
        cells.resize(mask+1);
    }
    void begin(int index,const std::array<uint16_t,16>& h,uint32_t t) {
        lane=index;
        current=t;
        const auto& s=lanes[lane];
        stream=s.classes&255u;
        kind=s.classes&15u;
        auto tag=s.classes;
        uint64_t bg=uint64_t(h[1])*8192u+h[0];
        uint64_t cg=s.groups;
        uint64_t p=h[0];
        auto gap=std::min(31u,s.gap);
        auto duration=std::min(31u,s.run);
        // Interpolate specific symbols with coarse clusters and different
        // lengths of the character-type history. Delimiter and number runs
        // each have their own prior context.
        pattern[0]=tag&0xfff;
        pattern[1]=tag&0xffffff;
        pattern[2]=tag&0xffffffffffffull;
        pattern[3]=(tag&0xffff)*8192+p;
        pattern[4]=(tag&0xffff)*67108864+bg;
        pattern[5]=(tag&255)*32+duration;
        pattern[6]=p*32+gap;
        pattern[7]=p*32+duration;
        pattern[8]=cg&0x1fffff;
        pattern[9]=(cg&0x1fffff)*8192+p;
        pattern[10]=s.reduced&((1ull<<39)-1);
        pattern[11]=s.reduced&((1ull<<52)-1);
        pattern[12]=s.words&((1ull<<26)-1);
        pattern[13]=(uint64_t(s.before_number)*16+kind)*32+std::min(31u,s.numbers);
        pattern[14]=uint64_t(s.anchor)*8192+p;
        pattern[15]=kind==0?((uint64_t(s.first)*8192+s.second)*16+std::min(15u,s.words_since))
                            :((uint64_t(s.first)*32+gap)*8192+p);
        for(unsigned j=0;j<NF;++j)
            pattern[j]=scramble(pattern[j]^(0xab10868aba7f036dULL*(j+1)));
    }
    void features(unsigned node,const float* gain, float* x) {
        for(unsigned i=0;i<NF;++i) {
            uint64_t h=scramble(pattern[i]^(node*0xd6e8feb86659fd93ULL));
            uint32_t sig=uint32_t(h>>32)|1u;
            Cell* base=cells.data()+(h&mask&~3u);
            Cell* chosen=base;
            for(unsigned j=0;j<4;++j) {
                if(base[j].tag==sig) {chosen=base+j;break;}
                if(base[j].last<chosen->last) chosen=base+j;
            }
            if(chosen->tag!=sig) {
                *chosen={};
                chosen->tag=sig;
            }
            row[i]=chosen;
            const auto& c=*chosen;
            unsigned a=c.count[0], b=c.count[1];
            float d=gain[b]-gain[a];
            x[4*i]=d;
            x[4*i+1]=gain[c.adapt[1]]-gain[c.adapt[0]];
            x[4*i+2]=float((!a)-(!b));
            x[4*i+3]=a+b<8?d:0;
        }
    }
    void observe(int bit) {
        for(auto* cell:row) cell->add(bit,current);
    }
    void finish(uint16_t id) {
        auto& s=lanes[lane];
        unsigned cat=s.suffix?15u:categories[id];
        s.suffix=!s.suffix && id>=cut;
        s.classes=(s.classes<<4)|cat;
        s.groups=(s.groups<<7)|(id*128u/alphabet);
        s.run=cat==unsigned(kind)?s.run+1:1;
        // 1 digits, 2 upper-case, 3 lower-case, 4 Han, 5..9 time and
        // numeral categories. Keep single representatives of numeric runs.
        if(cat==1) {
            if(kind!=1) s.before_number=s.prior;
            ++s.numbers;
        } else s.numbers=0;
        unsigned unit=cat==1?0u:id+1u;
        if(cat!=1 || kind!=1) s.reduced=(s.reduced<<13)+unit;
        if(cat>=4 && cat<=9) s.words=(s.words<<13)+id;
        if(cat==0) {
            s.words_since=s.gap;
            s.gap=0;
            s.anchor=s.prior;
        } else {
            if(!s.gap) {s.first=id;s.second=0;}
            else if(s.gap==1) s.second=id;
            ++s.gap;
        }
        s.prior=id;
    }
};
