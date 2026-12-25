// Online bitwise context mixing. All tables are initialized empty on both ends.
// No corpus-specific probabilities or dictionaries are compiled into this file.
#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <memory>
#include <stdexcept>
#include <vector>

namespace dense {
constexpr int UNIT = 32768;
#ifdef BRG_PLUS
#ifdef BRG_ENHANCED
#if defined(BRG_FEED)
constexpr int INPUTS = 384;
#elif defined(BRG_DUET) || defined(BRG_ONLINE_LSTM)
constexpr int INPUTS = 336;
#elif defined(BRG_RETRIEVAL)
constexpr int INPUTS = 320;
#elif defined(BRG_FIELDS)
constexpr int INPUTS = 304;
#elif defined(BRG_CONTINUATION)
constexpr int INPUTS = 240;
#elif defined(BRG_FUSION)
constexpr int INPUTS = 192;
#else
constexpr int INPUTS = 160;
#endif
#else
constexpr int INPUTS = 128;
#endif
constexpr int MAPS = 20;
#ifdef BRG_FIELDS
constexpr int EXPERTS = 18;
#else
constexpr int EXPERTS = 14;
#endif
#include "windows.hpp"
#include "network.hpp"
#else
constexpr int INPUTS = 64;
constexpr int MAPS = 12;
constexpr int EXPERTS = 9;
#endif
constexpr int RUNS = 8;
constexpr int orders[] = {1,2,3,4,6,8,12,16};

inline uint64_t scramble(uint64_t x) {
    x ^= x >> 29;
    x *= 0x9e3779b185ebca87ULL;
    x ^= x >> 32;
    x *= 0xd6e8feb86659fd93ULL;
    return x ^ (x >> 27);
}
inline unsigned log2floor(unsigned x) {
    return 31u - __builtin_clz(x | 1);
}
struct Cell {
    uint32_t tag, last;
    uint16_t count[2];
    uint8_t adapt[2], run, bit;
    void add(int b, uint32_t now) {
        if (count[b] == 65535) {
            count[0] = (count[0]+1) >> 1;
            count[1] = (count[1]+1) >> 1;
        }
        ++count[b];
        // Discount opposite evidence after contradictory observations.
        unsigned v = adapt[1-b];
        if (v > 5) adapt[1-b] = 4 + (v >> 2);
        if (adapt[b] < 255) ++adapt[b];
        run = bit == b ? std::min(255, run+1) : 1;
        bit = b;
        last = now;
    }
};
static_assert(sizeof(Cell) == 16);
struct Copy {
    uint32_t key, pos;
    uint16_t value;
    uint8_t run, unused;
};
struct alignas(64) Expert {
    float w[INPUTS];
};

// Changing these settings changes the codec, so they are recorded in the archive.
struct Config {
    int depth, lanes, memory, rate;
    bool neural;
    int features = -1;
    bool paired = false, lstm = false;
};
inline int setting(const char* name, int fallback) {
    return std::getenv(name) ? std::atoi(std::getenv(name)) : fallback;
}
#ifdef BRG_ENHANCED
#include "history.hpp"
#endif
#ifdef BRG_RADIX
#include "singletons.hpp"
#endif
#ifdef BRG_FUSION
#include "lexical.hpp"
#include "gated.hpp"
#endif
#ifdef BRG_CACHE
#include "cache.hpp"
#endif
#ifdef BRG_BLEND
#include "blend.hpp"
#endif
#ifdef BRG_CONTINUATION
#include "continuation.hpp"
#endif
#ifdef BRG_FIELDS
#include "fields.hpp"
#endif
#ifdef BRG_RETRIEVAL
#include "retrieval.hpp"
#endif
#ifdef BRG_DUET
#include "duet.hpp"
#endif
#ifdef BRG_RELIABILITY
#include "reliability.hpp"
#endif
#ifdef BRG_FEED
#include "feed.hpp"
#include "category.hpp"
#endif
#ifdef BRG_ONLINE_LSTM
#include "online_lstm.hpp"
#endif

class Mixer {
    Config cfg;
    int alphabet;
    uint64_t hash_mask, copy_mask;
    std::unique_ptr<Cell[]> hashed, single, local, global;
    std::unique_ptr<Copy[]> dict;
    std::vector<std::array<uint16_t,16>> ring;
    std::vector<uint32_t> times;
    std::vector<Expert> weights;
    float logits[65536], shortlog[256];
    int16_t sigmoid[24577];
    uint64_t keys[MAPS]{};
    uint32_t t = 0;
    int lane = -1, step = 0, node = 1, guess = 0, prev = 0;
    int copy_n = 0, longest = 0, location = 0;
    int best = -1, repeat = 0, recent = 0;
    int prob1 = 0;
    uint32_t confidence = 0;
    int previous_loss = 0;
    Copy* seen[RUNS]{};
    Cell* active[MAPS]{};
    Expert* selected[EXPERTS]{};
    float rates[EXPERTS]{};
    float global_rate;
#ifdef BRG_PLUS
#ifdef BRG_ENHANCED
    History history;
    SuffixMass suffix_mass;
#ifdef BRG_RADIX
    UnaryPaths unary;
#endif
#endif
    Windows windows;
    Calibrator nonlinear;
    CalibrationTable calibration;
    int flags = setting("BRG_FEATURES", 31);
    float adapt_rate=1;
    int masks() const { return flags&2 ? MAPS : 12; }
    int experts() const { return flags&8 ? EXPERTS : 9; }
#else
    static constexpr int masks() { return MAPS; }
    static constexpr int experts() { return EXPERTS; }
#endif
    alignas(64) float x[INPUTS]{};
#ifdef BRG_FUSION
    Lexical<128> lexical;
    Gated<128,12> recurrent;
    std::vector<int> lane_errors;
#endif
#ifdef BRG_CACHE
    Cache cache;
#endif
#ifdef BRG_BLEND
    Blend blend;
#endif
#ifdef BRG_CONTINUATION
    Continuations continuations;
#endif
#ifdef BRG_FIELDS
    Fields fields;
#endif
#ifdef BRG_RETRIEVAL
    Retrieval retrieval;
#endif
#ifdef BRG_DUET
    Duet duet;
#endif
#ifdef BRG_RELIABILITY
    Reliability reliability;
#endif
#ifdef BRG_FEED
    Feedforward<BRG_FEED,BRG_FEED_RATE> projection;
    CategoryMix category;
#endif
#ifdef BRG_ONLINE_LSTM
#if defined(BRG_ENSEMBLE) && defined(BRG_FEED)
    OnlineLSTM<192,24> online;
#else
    OnlineLSTM<160,24> online;
#endif
#endif
    void choose(int i, int index, float r) {
        selected[i] = &weights[index];
#ifdef BRG_BLEND
        r *= blend.scale(index);
#endif
#ifdef BRG_RELIABILITY
        float s=1.f+.0001f*(++blend.visits[index]);
        r*=std::clamp(2.f/std::sqrt(s),.18f,2.f);
#endif
        rates[i] = r;
    }
    inline Cell* lookup(int i, bool find_only=false) {
        if (i == 0) return &global[node];
        if (i == 1) return &local[lane*alphabet + node];
        if (i == 2) return &single[uint64_t(prev)*alphabet + node];
        uint64_t h = scramble(keys[i] ^ (uint64_t(node)*0x9e3779b97f4a7c15ULL));
        Cell* c = &hashed[h & hash_mask];
        uint32_t signature = (h >> 32) | 1;
#ifdef BRG_PLUS
        if (flags&16) {
            auto cells=&hashed[h & hash_mask & ~3ULL];
            c=cells;
#ifdef BRG_RADIX
            uint32_t worst=0;
#endif
            for (int k=0;k<4;++k) {
                if (cells[k].tag==signature) return cells+k;
#ifdef BRG_RADIX
                if (flags & 512) {
                    auto& candidate=cells[k];
                    unsigned n=candidate.count[0]+candidate.count[1];
                    auto score=candidate.last ? ((t-candidate.last)>>(log2floor(n)/2)):UINT32_MAX;
                    if (score>worst) { c=&candidate; worst=score; }
                    continue;
                }
#endif
                if (cells[k].last<c->last) c=cells+k;
            }
        }
#endif
        if (c->tag != signature) {
            if (find_only) return nullptr;
            *c = {};
            c->tag = signature;
        }
        return c;
    }
#ifdef BRG_RADIX
    void promote(int j,int id) {
        const auto& prev_symbol=unary.selected[j].value;
        node=1;
        for (int b=cfg.depth-1;b>=0;--b) {
            int digit=(prev_symbol.id>>b)&1;
            Cell* c=lookup(j);
            auto tag=c->tag;
            *c=prev_symbol.cell(sign(digit));
            c->tag=tag;
            node=node*2+digit;
        }
        node=1;
        for (int b=cfg.depth-1;b>=0;--b) {
            int digit=(id>>b)&1;
            lookup(j)->add(digit,t);
            node=node*2+digit;
        }
    }
#endif
    static int sign(int bit) { return bit*2-1; }
    inline int vote(int symbol) const {
        const int bits = cfg.depth-step;
        if (symbol < 0 || ((symbol+alphabet) >> bits) != node) return 0;
        return sign((symbol >> (bits-1)) & 1);
    }
public:
    explicit Mixer(Config c):cfg(c) {
#ifdef BRG_RADIX
        constexpr int max_memory=31;
#else
        constexpr int max_memory=29;
#endif
        if (c.depth < 8 || c.depth > 13 || c.memory < 15 || c.memory > max_memory
                || c.lanes < 1 || c.lanes > 8192 || c.rate < 1 || c.rate > 500)
            throw std::runtime_error("invalid context mixing configuration");
        alphabet = 1 << c.depth;
        hash_mask = (1ULL << c.memory)-1;
        copy_mask = (1ULL << (c.memory-2))-1;
        // Groups with no observations start at probability 1/2.
        hashed.reset(new Cell[hash_mask+1]());
        single.reset(new Cell[uint64_t(alphabet)*alphabet]());
        local.reset(new Cell[uint64_t(alphabet)*c.lanes]());
        global.reset(new Cell[alphabet]());
        dict.reset(new Copy[copy_mask+1]());
        ring.resize(c.lanes);
        times.resize(c.lanes);
#ifdef BRG_PLUS
        if (c.features>=0) flags=c.features;
#ifdef BRG_ENHANCED
        if ((flags&128) && !(flags&2)) throw std::runtime_error("suffix interpolation requires extra contexts");
        if (flags&256) history.init(c);
#ifdef BRG_RADIX
        if (flags&1024) unary.init(c.memory);
#endif
#endif
        if (flags&1) windows.init(alphabet,c.lanes);
        weights.resize(32768);
#else
        weights.resize(16384);
#endif
        for (int i=0; i<65536; ++i)
            logits[i] = float(0.25*std::log(i+0.25));
        for (int i=0; i<256; ++i)
            shortlog[i] = float(0.25*std::log(i+1.0));
        for (int i=0; i<=24576; ++i) {
            double p = UNIT/(1.0+std::exp((12288-i)/1024.0));
            sigmoid[i] = std::clamp(int(p+0.5), 1, UNIT-1);
        }
        global_rate = cfg.rate * .0001f;
#ifdef BRG_RELIABILITY
        reliability.init(c,sigmoid,logits);
#endif
#ifdef BRG_FEED
        projection.init(c,sigmoid);
#endif
#ifdef BRG_ONLINE_LSTM
        if (cfg.lstm) online.init(c,sigmoid);
#endif
#ifdef BRG_FUSION
        if (flags&2048) lexical.init(c,sigmoid,flags);
        if (flags&65536) recurrent.init(c,sigmoid,flags);
        lane_errors.resize(cfg.lanes);
#endif
#ifdef BRG_CACHE
        cache.init(c,flags);
#endif
#ifdef BRG_BLEND
        blend.init(c,flags);
#endif
#ifdef BRG_CONTINUATION
        continuations.init(c);
#endif
#ifdef BRG_FIELDS
        fields.init(c);
#ifdef BRG_FEED
        category.init(c,fields);
#endif
#endif
#ifdef BRG_RETRIEVAL
        if (!(flags&2097152)) throw std::runtime_error("retrieval requires the lane cache");
        retrieval.init(c);
#endif
#ifdef BRG_DUET
#ifdef BRG_STACK
        if (cfg.paired)
#endif
        duet.init(c);
#endif
        if (c.neural) weights[0].w[1] = 4;
        else {
            weights[0].w[16] = 1.6f;
            weights[0].w[24] = 1.6f;
            weights[0].w[28] = 1.2f;
        }
    }
    void begin(int top) {
        guess = top;
        node = 1;
        step = 0;
        ++t;
        lane = t % cfg.lanes;
        auto& last = ring[lane];
        prev = last[0];
#ifdef BRG_RELIABILITY
        reliability.begin(lane);
#endif
#ifdef BRG_ONLINE_LSTM
        if (cfg.lstm) online.begin(lane,prev);
#endif
#ifdef BRG_ENHANCED
        if (flags&256) history.begin(t,lane,prev,last[1]);
#endif
        uint64_t suffix[16];
        uint64_t hash = 1;
        for (int i=0; i<16; ++i) {
            hash = hash * 0x9e3779b1UL + last[i] + 1;
            suffix[i] = hash;
        }
#ifdef BRG_FEED
        projection.begin(last,suffix);
        category.begin(lane,fields,last);
#endif
        keys[3] = suffix[1]; // 2,3,4,6 characters
#ifdef BRG_FUSION
        previous_loss=lane_errors[lane];
        if (flags&2048) lexical.begin(last,suffix);
        if (flags&65536) recurrent.begin(lane,prev);
#endif
#ifdef BRG_CACHE
        cache.begin(lane,last);
#endif
#ifdef BRG_CONTINUATION
        continuations.start(lane,alphabet);
#endif
#ifdef BRG_FIELDS
        fields.begin(lane,last,t);
#endif
#ifdef BRG_RETRIEVAL
        retrieval.begin(lane,last,cache);
#endif
        keys[4] = suffix[2];
        keys[5] = suffix[3];
        keys[6] = suffix[5];
        keys[7] = uint64_t(last[1])+0x10000000000001ULL;
        keys[8] = last[2] * 65537u + last[0]+0x20000000000001ULL;
        keys[9] = last[2] * 65537u + last[1]+0x30000000000001ULL;
        keys[10] = uint64_t(lane)*65537 + last[0] + 0x40000000000001ULL;
        keys[11] = (uint64_t(lane)*65537 + last[0])*65537 + last[1] + 0x50000000000001ULL;
#ifdef BRG_PLUS
        keys[12] = suffix[4];
        keys[13] = suffix[7];
        keys[14] = uint64_t(last[2])+0x60000000000001ULL;
        keys[15] = uint64_t(last[3])*65537 + last[0] + 0x70000000000001ULL;
        keys[16] = (uint64_t(last[3])*65537+last[1])*65537 + last[0] + 0x80000000000001ULL;
        keys[17] = uint64_t(last[0])*65537 + (last[1]>>4) + 0x90000000000001ULL;
        keys[18] = uint64_t(last[0]>>3) + 0xa0000000000001ULL;
        keys[19] = uint64_t(lane)*65537 + (last[0]>>3) + 0xb0000000000001ULL;
#endif
#ifdef BRG_RADIX
        if (flags&1024) {
            for (int j=3;j<masks();++j)
                if (!unary.find(j,keys[j])) unary.selected[j].path=!lookup(j,true);
        }
#endif
        best = -1;
        repeat = longest = recent = copy_n = 0;
        for (int j=0; j<RUNS && times[lane] >= unsigned(orders[j]); ++j) {
            uint64_t h = scramble(suffix[orders[j]-1]);
            Copy* e = &dict[h & copy_mask];
            uint32_t signature = (h >> 32) | 1;
            seen[copy_n++] = e;
            if (e->key != signature) {
                *e = {};
                e->key = signature;
            } else if (e->run) {
                best = e->value;
                longest = j+1;
                repeat = e->run;
                recent = t-e->pos < unsigned(cfg.lanes*1024) && ((t-e->pos)%cfg.lanes == 0);
            }
        }
        location = std::min(15u, log2floor(times[lane]+1));
        confidence = 0;
#ifdef BRG_BLEND
        blend.begin(t,lane,best,guess,longest,repeat,recent,location);
#endif
    }
#ifdef BRG_DUET
    void peer(int top) { duet.begin(lane,top); }
    inline int predict_pair(int a,int b) {
        int p=duet.prepare(a,b,guess,vote(guess),vote(duet.top),logits,x+304);
        return predict(p);
    }
#endif
    inline int predict(int p0) {
        // Start with a causal Transformer log-odds, if available. The other
        // experts can override it when a local context or match is stronger.
        int g = cfg.neural ? vote(guess) : 0;
        int m = vote(best);
        x[0] = 1;
        x[1] = cfg.neural ? logits[UNIT-p0] - logits[p0] : 0;
        x[2] = g;
        x[3] = m;
        x[4] = m * longest * .25f;
        x[5] = m * shortlog[repeat];
        x[6] = m * recent;
        x[7] = g && m && g == m ? g : 0;
        for (int j=0; j<RUNS; ++j)
            x[8+j] = j < copy_n && seen[j]->run ? vote(seen[j]->value) * .5f : 0;
        int highest = 0;
        for (int j=0; j<masks(); ++j) {
            Cell* c;
#ifdef BRG_RADIX
            if ((flags&1024) && j>=3 && unary.selected[j].path) {
                auto& s=unary.selected[j];
                s.current=s.value.cell(vote(s.value.id));
                c=&s.current;
            } else
#endif
                c=lookup(j);
            active[j]=c;
            int base = 16 + 4*j;
            if (c->last) {
                x[base] = logits[c->count[1]] - logits[c->count[0]];
                x[base+1] = logits[c->adapt[1]] - logits[c->adapt[0]];
                x[base+2] = sign(c->bit)*shortlog[c->run];
                unsigned age = t-c->last;
                x[base+3] = age < unsigned(cfg.lanes * 512) && (age%cfg.lanes == 0)
                              ? sign(c->bit)*.5f : 0.f;
                if (j <= 6) highest = j;
            } else {
                x[base] = x[base+1] = x[base+2] = x[base+3] = 0;
            }
        }
        Cell* strongest = active[highest];
        int evidence = std::min(15u, log2floor(strongest->count[0]+strongest->count[1]));
        int certain = strongest->count[0] == 0 || strongest->count[1] == 0;
        int frequency = std::min(15u, log2floor(prev+1));
        int cls = (longest*2 + recent) * 2 + int(m != 0);
        int block = cfg.neural ? std::min(7, int(std::abs(x[1])*4)) : frequency/2;
        choose(0, 0, 0.20f);
        choose(1, 1+node, 2.00f);
        choose(2, 8200+step*16+frequency, 1.00f);
        choose(3, 8500+highest*32+evidence*2+certain, 0.90f);
        choose(4, 8800+cls*16+step, 0.70f);
        choose(5, 9400+block*32+highest*4+certain*2+(m!=0), 0.55f);
        choose(6, 9700+frequency*16+std::min(15,previous_loss/2), 0.55f);
        choose(7, 10000+std::min(4095, prev), 1.20f);
        choose(8, 14100+highest*16+step, 0.50f);
#ifdef BRG_PLUS
        if (flags&1) windows.features(lane,node,x+96,logits,x[16]);
        if (flags&8) {
            for (int i=0;i<8;++i) {
                Cell* c=active[i];
                x[112+2*i] = c->last && (!c->count[0] || !c->count[1]) ? sign(c->bit) : 0;
                x[113+2*i] = c->last && c->run==1? sign(c->bit)*.5f:0;
            }
            choose(9, 14400+(node&255)*16+frequency, 1.0f);
            choose(10, 18500+std::min(4095,prev/8*8+std::min(7,highest)), .85f);
            choose(11, 22600+step*256+highest*32+block*4+(g!=0)*2+(m!=0), .75f);
            choose(12, 26700+highest*256+std::min(15, previous_loss/2)*16+frequency, .70f);
            choose(13, 28750+log2floor(node)*128+std::min(7,evidence)*16+location, .60f);
#ifdef BRG_FIELDS
            choose(14, 30320+fields.group()*16+fields.run(), .65f);
            choose(15, 30576+fields.stream, .50f);
            choose(16, 30832+fields.group()*16+fields.distance(), .55f);
            choose(17, 31088+fields.group()*64+std::min(7,highest)*8+block, .75f);
#endif
        }
#ifdef BRG_ENHANCED
        if (flags&128) suffix_mass.features(step,active,logits,x+128);
        if (flags&256) history.features(cfg.depth-step-1,logits,x+144);
#ifdef BRG_FUSION
        if (flags&2048) lexical.predict(node,evidence,certain,longest,x+160);
        if (flags&65536) recurrent.predict(node,certain,evidence,x+168);
#endif
#ifdef BRG_CACHE
        cache.features(node,cfg.depth-step-1,logits,x+176);
#endif
#ifdef BRG_CONTINUATION
        continuations.features(cfg.depth-step-1,logits,x+192);
#endif
#ifdef BRG_FIELDS
        fields.features(node,logits,x+240);
#endif
#ifdef BRG_FEED
        projection.predict(node,longest,evidence,certain,x,x+336);
        category.features(node,logits,x+352);
#endif
#ifdef BRG_ONLINE_LSTM
        if (cfg.lstm) online.predict(node,x,longest,evidence,certain,x+304);
#endif
#ifdef BRG_RETRIEVAL
        retrieval.features(cfg.depth-step-1,logits,x+304);
#endif
#endif
        if (flags&4) {
            float energy=0;
            for (int k=0;k<INPUTS;++k) energy+=x[k]*x[k];
            adapt_rate=30.f/(12.f+energy);
        }
#endif
        float z = 0;
        for (int i=0; i<experts(); ++i) {
            float partial = 0;
#ifdef BRG_ENHANCED
            float acc[8]{};
            for (int k=0; k<INPUTS; k+=8)
                for (int j=0; j<8;++j) acc[j]+=selected[i]->w[k+j]*x[k+j];
            for (float a:acc) partial+=a;
#else
            for (int k=0; k<INPUTS; ++k)
                partial += selected[i]->w[k]*x[k];
#endif
            z += partial;
        }
#ifdef BRG_PLUS
        if (flags&32) z+=nonlinear.forward(x);
#ifdef BRG_BLEND
        if (flags&8388608) z+=blend.forward(z,x,step,highest,evidence,certain,frequency,g,m,active);
#endif
        if (flags&64) z=calibration.correct(z,step,longest,highest,m!=0,g==m);
#endif
#ifdef BRG_RELIABILITY
        z+=reliability.predict(x,z,step,highest,evidence,certain,g,m,longest,repeat,recent,
                              previous_loss,fields.group(),fields.run());
#endif
        prob1 = sigmoid[12288+std::clamp(int(z*1024),-12288,12288)];
        return UNIT-prob1;
    }
    inline void observe(int b) {
#ifdef BRG_DUET
#ifdef BRG_STACK
        if (cfg.paired)
#endif
        duet.observe(b);
#endif
#ifdef BRG_RELIABILITY
        reliability.observe(prob1,b);
#endif
#ifdef BRG_FEED
        projection.observe(b,float(b)-prob1*(1.f/UNIT));
#endif
#ifdef BRG_ONLINE_LSTM
        if (cfg.lstm) online.observe(b,float(b)-prob1*(1.f/UNIT));
#endif
#ifdef BRG_BLEND
        blend.observe(x,prob1,b);
#endif
#ifdef BRG_FUSION
        if (flags&2048) lexical.observe(b,float(b)-prob1*(1.f/UNIT));
        if (flags&65536) recurrent.observe(b,float(b)-prob1*(1.f/UNIT));
#endif
#ifdef BRG_CACHE
        cache.update(cfg.depth-step-1,b);
#endif
#ifdef BRG_CONTINUATION
        continuations.observe(b);
#endif
#ifdef BRG_FIELDS
        fields.observe(b);
#endif
#ifdef BRG_RETRIEVAL
        retrieval.observe(cfg.depth-step-1,b);
#endif
#ifdef BRG_ENHANCED
        if (flags&128) suffix_mass.update(b);
        if (flags&256) history.update(cfg.depth-step-1,b);
#endif
        float error = (float(b) - prob1*(1.f/UNIT)) * global_rate;
#ifdef BRG_PLUS
        if (flags&32) nonlinear.update(x,float(b)-prob1*(1.f/UNIT));
        if (flags&64) calibration.update(float(b)-prob1*(1.f/UNIT));
        error *= adapt_rate;
#endif
        for (int i=0; i<experts(); ++i) {
            float factor = error*rates[i];
            float* w = selected[i]->w;
            for (int k=0; k<INPUTS; ++k)
                w[k] += factor*x[k];
        }
        confidence += 15-log2floor(b ? prob1 : UNIT-prob1);
        for (int j=0;j<masks();++j) active[j]->add(b, t);
        node = node*2 + b;
        if (++step < cfg.depth) return;
        int id = node-alphabet;
#ifdef BRG_DUET
#ifdef BRG_STACK
        if (cfg.paired)
#endif
        duet.finish(guess,id);
#endif
#ifdef BRG_RELIABILITY
        reliability.finish();
#endif
#ifdef BRG_FEED
        projection.finish();
        category.finish(id);
#endif
#ifdef BRG_ONLINE_LSTM
        if (cfg.lstm) online.finish();
#endif
#ifdef BRG_RADIX
        if (flags&1024) {
            for (int j=3;j<masks();++j)
                if (unary.selected[j].path && !unary.store(j,id,t)) promote(j,id);
        }
#endif
#ifdef BRG_ENHANCED
        if (flags&256) history.finish(id);
#endif
        previous_loss = confidence-cfg.depth;
#ifdef BRG_FUSION
        lane_errors[lane]=previous_loss;
        if (flags&2048) lexical.finish();
        if (flags&65536) recurrent.finish();
#endif
#ifdef BRG_CACHE
        cache.finish(id);
#endif
#ifdef BRG_CONTINUATION
        continuations.finish(id);
#endif
#ifdef BRG_FIELDS
        fields.finish(id);
#endif
#ifdef BRG_RETRIEVAL
        retrieval.finish(id);
#endif
#ifdef BRG_BLEND
        blend.finish(id);
#endif
        for (int j=0; j<copy_n; ++j) {
            Copy* e = seen[j];
            e->pos = t;
            e->run = e->value == id ? std::min(255, e->run+1) : 1;
            e->value = id;
        }
        auto& last = ring[lane];
        for (int k=15; k>0; --k) last[k] = last[k-1];
        last[0] = id;
#ifdef BRG_PLUS
        if (flags&1) windows.advance(lane, times[lane], id);
#endif
        ++times[lane];
    }
};
}
inline dense::Mixer& context_mixer(int depth) {
    static dense::Mixer mixer({depth, dense::setting("BRG_LANES",64),
            dense::setting("BRG_MEMORY",26), dense::setting("BRG_RATE",10), true});
    return mixer;
}
