// Diagonal gated recurrence with independent states for interleaved lanes.
// The input symbol controls both the candidate and the retention factor.
// Only decoded symbols enter the recurrence. Gradients through up to K
// previous steps use the original states, gates and candidates from that lane.
#pragma once

template<int D, int K>
struct Gated {
    struct alignas(64) Vector {
        float w[D]{}, sum=.25f;
    };
    struct Row {
        Vector word;
        Vector retention;
    };
    struct Step {
        int token;
        float value[D], previous[D], gate[D];
    };
    struct Lane {
        Step path[K]{};
        float state[D]{};
        unsigned head=0;
    };
    std::vector<Lane> lanes;
    std::vector<Row> rows;
    std::vector<Vector> output;
    const int16_t *sigmoid=nullptr;
    int flags=0, lane=0, node=0;
    float prediction=0, alpha=.09f;
    alignas(64) float gradient[D]{};

    static float dot(const float* a,const float* b) {
        float sums[8]{};
        for (int i=0;i<D;i+=8)
            for (int j=0;j<8;++j) sums[j]+=a[i+j]*b[i+j];
        float total=0;
        for (float s:sums) total+=s;
        return total;
    }
    static float gain(Vector& v, float norm, float lr) {
        v.sum=std::min(50000.f,v.sum+norm);
        return lr/std::sqrt(std::sqrt(v.sum));
    }
    void init(const Config& c, const int16_t* table,int f) {
        flags=f;
        if (flags&131072) alpha=.17f;
        lanes.resize(c.lanes);
        output.resize(1u<<c.depth);
        rows.resize(1u<<c.depth);
        sigmoid=table;
        uint32_t seed=81231;
        for (auto& row:output)
            for (float& w:row.w) {
                seed=seed*1664525u+1013904223u;
                w=(float(seed>>16)-32768.f)*(.09f/32768.f);
            }
        for (auto& row:rows) {
            for (int i=0;i<D;++i) {
                row.retention.w[i]=.15f+.8f*float(i)/D;
                if ((flags&524288) && i<D/4) row.retention.w[i]=0;
            }
        }
    }
    void begin(int lane_id,int prev) {
        lane=lane_id;
        auto& l=lanes[lane];
        auto& s=l.path[l.head++%K];
        s.token=prev;
        const auto& in=rows[prev];
        std::fill_n(gradient,D,0.f);
        for (int i=0;i<D;++i) {
            float f=in.retention.w[i];
            float a=in.word.w[i];
            s.previous[i]=l.state[i];
            s.value[i]=a;
            s.gate[i]=f;
            l.state[i]=f*l.state[i]+(1.f-f)*a;
        }
    }
    void predict(int id, int certainty, int evidence, float *x) {
        node=id;
        const auto& s=lanes[lane];
        const auto& latest=s.path[(s.head-1)%K];
        const auto& w=output[node].w;
        float z=dot(w,s.state);
        prediction=sigmoid[12288+std::clamp(int(z*1024),-12288,12288)]*(1.f/UNIT);
        x[0]=std::clamp(z,-10.f,10.f)*.25f;
        x[1]=std::clamp(dot(w,latest.previous),-8.f,8.f)*.25f;
        x[2]=certainty?x[0]:0;
        x[3]=evidence<2?x[0]:0;
        x[4]=std::clamp(dot(w,latest.value),-10.f,10.f)*.25f;
        x[5]=prediction-.5f;
        x[6]=z>0?.5f:-.5f;
        x[7]=std::clamp(z,-1.f,1.f);
    }
    void observe(int bit,float residual) {
        float err=float(bit)-prediction;
        if (flags&262144) err=.25f*err+.75f*residual;
        auto& out=output[node];
        float g=err*gain(out,err*err,alpha);
        const float *h=lanes[lane].state;
        for (int i=0;i<D;++i) {
            gradient[i]+=out.w[i]*err;
            out.w[i]+=h[i]*g;
        }
    }
    void finish() {
        const auto& l=lanes[lane];
        float norm=dot(gradient,gradient)/D;
        float lr=alpha/std::sqrt(1.f+12.f*norm);
        for (unsigned t=0;t<std::min<unsigned>(l.head,K);++t) {
            const auto& s=l.path[(l.head-1-t)%K];
            auto& in=rows[s.token];
            float scale=1.f/(1.f+t);
            float gv=gain(in.word,norm*scale*scale,lr);
            float gf=gain(in.retention,norm*scale*scale,lr*.45f);
            for (int i=0;i<D;++i) {
                float g=gradient[i];
                float f=s.gate[i];
                float a=in.word.w[i]+gv*g*(1.f-f);
                in.word.w[i]=std::clamp(a,-4.f,4.f);
                float r=in.retention.w[i]+gf*g*(s.previous[i]-s.value[i]);
                in.retention.w[i]=std::clamp(r,0.f,.995f);
                gradient[i]=g*f;
            }
        }
    }
};
