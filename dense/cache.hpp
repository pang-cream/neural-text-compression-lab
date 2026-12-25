// Token-level interpolation in addition to the bitwise context statistics.
// A single update after decoding the full token records the continuation only
// once, even when its binary code shares a long prefix with earlier tokens.
#pragma once
struct Cache {
    static constexpr int SPAN=4096, MAX_CANDIDATES=512, FEATURES=6;
    struct Recent {
        uint32_t newer=0,older=0,freq=0,last=0;
    };
    struct Lane {
        std::vector<Recent> links;
        std::array<uint16_t,SPAN> ids{};
        uint32_t first=0, clock=0;
        void add(uint32_t w) {
            if (clock>=SPAN) --links[ids[clock&(SPAN-1)]].freq;
            ids[clock&(SPAN-1)]=w;
            auto& hit=links[w];
            ++hit.freq;
            if (first!=w) {
                if (hit.newer) links[hit.newer].older=hit.older;
                if (hit.older) links[hit.older].newer=hit.newer;
                hit.newer=0;
                hit.older=first;
                if (first) links[first].newer=w;
                first=w;
            }
            hit.last=++clock;
        }
    };
    struct Candidate { int id; float vote[FEATURES]; };
    Candidate candidates[MAX_CANDIDATES]{};
    std::vector<Lane> local;
    std::vector<uint32_t> counts, global, continuation, broad;
    std::vector<uint16_t> distinct;
    int lane=0,size=0,flags=0,offset=0,other=0,coarse=0,count=0;
    float inv_types=0, diversity=0;
    void init(const Config& c,int f) {
        flags=f;
        size=1<<c.depth;
        counts.resize(2*size_t(size)*size);
        global.resize(2*size);
        distinct.resize(2*size_t(size)*size);
        continuation.resize(2*size);
        broad.resize(2*size*(size/16));
        if (f&2097152) {
            local.resize(c.lanes);
            for (auto& l:local) l.links.resize(size+1);
        }
    }
    void begin(int idx,const std::array<uint16_t,16>& h) {
        lane=idx;
        offset=2*size*h[0];
        other=2*size*h[1];
        coarse=2*size*(h[0]>>4);
        inv_types=1.f/(continuation[1]+1.f);
        diversity=distinct[offset+1]*inv_types;
        if (!(flags&2097152)) return;
        const auto& l=local[idx];
        count=0;
        const int limit=flags&4194304 ? MAX_CANDIDATES : 128;
        // Compute a local cache distribution modulated by global bigram
        // likelihood ratios. Scales cancel within each conditional branch.
        float weight=(counts[offset+1]+1.f)/(global[1]+1.f);
        float weight2=(counts[other+1]+1.f)/(global[1]+1.f);
        float cweight=(broad[coarse+1]+1.f)/(global[1]+1.f);
        for (unsigned i=l.first; i && count<limit;) {
            const auto& e=l.links[i];
            if (!e.freq) break;
            const int id=int(i)-1, k=size+id;
            float n=global[k], raw=counts[offset+k], cl=broad[coarse+k], back=counts[other+k];
            float r=std::min(256.f,(raw+weight*n*.2f)/(weight*n+.35f));
            float b=std::min(128.f,(back+weight2*n*.2f)/(weight2*n+.35f));
            float u=std::min(128.f,(cl+cweight*n*.1f)/(cweight*n+1.f));
            float tf=std::sqrt(float(e.freq));
            float fresh=96.f/(96.f+(l.clock-e.last));
            auto& a=candidates[count++];
            a.id=id;
            a.vote[0]=fresh;
            a.vote[1]=tf*r;
            a.vote[2]=fresh*r;
            a.vote[3]=tf*u;
            a.vote[4]=tf*b;
            a.vote[5]=tf*std::sqrt(1.f+r)*std::sqrt(1.f+u)*std::sqrt(1.f+b);
            i=e.older;
        }
    }
    void features(int node,int shift,const float* gain,float *x) const {
        int a=node*2, b=a+1;
        if (flags&1048576) {
            auto kn=[&](int start,float scale,float discount,int p) {
                return (counts[start+p]-discount*distinct[start+p])+
                        discount*scale*(continuation[p]+.125f);
            };
            auto logit=[&](float left,float right) {
                int v=int(32768.f*right/(left+right+1.e-9f)+.5f);
                v=std::clamp(v,0,32768);
                return gain[v]-gain[32768-v];
            };
            float m=diversity+.0001f;
            x[0]=logit(kn(offset,m,.8f,a),kn(offset,m,.8f,b));
            x[1]=logit(kn(offset,m,.4f,a),kn(offset,m,.4f,b));
            x[2]=logit(continuation[a]+.15f,continuation[b]+.15f);
            x[3]=logit(distinct[offset+a]+.15f,distinct[offset+b]+.15f);
            x[4]=logit(broad[coarse+a]+.15f,broad[coarse+b]+.15f);
            float s=distinct[other+1]*inv_types+.0001f;
            x[5]=logit(kn(other,s,.8f,a),kn(other,s,.8f,b));
        }
        if (!(flags&2097152)) return;
        float votes[2][FEATURES]{};
        for (int j=0;j<count;++j) {
            const auto& c=candidates[j];
            auto out=votes[(c.id>>shift)&1];
            for (int k=0;k<FEATURES;++k) out[k]+=c.vote[k];
        }
        for (int k=0;k<FEATURES;++k) {
            float left=votes[0][k],right=votes[1][k];
            float f=k==0?.06f:.6f;
            int prob=int(32768.f*(right+f)/(left+right+2*f)+.5f);
            prob=std::clamp(prob,0,32768);
            x[6+k]=gain[prob]-gain[32768-prob];
            if (k<4) x[12+k]=(left==0)-(right==0);
        }
    }
    void update(int shift,int bit) {
        if (!shift) return;
        int n=0;
        for (int j=0;j<count;++j)
            if (((candidates[j].id>>shift)&1)==bit) candidates[n++]=candidates[j];
        count=n;
    }
    void finish(int id) {
        int k=size+id;
        bool unique=!counts[offset+k];
        for (;k;k>>=1) {
            ++global[k];
            ++counts[offset+k];
            ++broad[coarse+k];
            if (unique) {
                ++distinct[offset+k];
                ++continuation[k];
            }
        }
        if (flags&2097152) local[lane].add(id+1);
    }
};
