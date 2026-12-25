// Online neural language model with a binary hierarchical softmax. Context
// embeddings and output nodes are learned independently on both sides. The
// encoder never passes a target to begin() or predict(). Inputs are updated
// only after the entire symbol has been decoded.
#pragma once

template<int D>
struct Lexical {
    struct alignas(64) Vector {
        float v[D]{};
        float mass=0.25f;
        float bias=0;
    };
    static constexpr int CONTEXTS = 15;
    std::vector<Vector> codes, labels;
    Vector* inputs[CONTEXTS]{};
    float gains[CONTEXTS]{};
    int used=0, width=0, row=0;
    uint32_t mask=0;
    alignas(64) float hidden[D]{}, gradient[D]{}, near[D]{};
    float prediction=0;
    const int16_t* sigmoid=nullptr;
    float alpha=0.06f;
    int flags=0;

    static float dot(const float* a,const float* b) {
        float parts[8]{};
        for (int i=0;i<D;i+=8)
            for (int j=0;j<8;++j) parts[j]+=a[i+j]*b[i+j];
        float v=0;
        for (float f:parts) v+=f;
        return v;
    }
    void init(const Config& c, const int16_t* table,int f) {
        width=1<<c.depth;
        flags=f;
        mask=(1u<<std::min(19,c.memory-5))-1;
        codes.resize(width*6 + mask+2);
        labels.resize(width);
        sigmoid=table;
        uint32_t seed=176261;
        for (auto& row:labels)
            for (float& w:row.v) {
                seed=seed*1664525u+1013904223u;
                w=(float(seed>>16)-32768.f)*(0.10f/32768.f);
            }
        if (flags&4096) alpha=0.13f;
        if (flags&8192) alpha=0.028f;
        if ((flags&12288)==12288) alpha=0.23f;
    }
    void add(uint32_t id,float gain) {
        inputs[used]=&codes[id];
        gains[used]=gain;
        ++used;
        for (int i=0;i<D;++i) hidden[i]+=gain*codes[id].v[i];
    }
    void begin(const std::array<uint16_t,16>& h,const uint64_t* suffix) {
        std::fill_n(gradient,D,0.f);
        std::fill_n(hidden,D,0.f);
        used=0;
        add(h[0],1.f);
        add(width+h[1],0.68f);
        add(2*width+h[2],0.45f);
        add(3*width+h[3],0.34f);
        add(4*width+(h[0]>>3),0.50f);
        add(4*width+width/2+(h[1]>>4),0.28f);
        std::copy_n(hidden,D,near);
        add(5*width+h[4],0.24f);
        add(5*width+h[5],0.20f);
        add(5*width+h[6],0.17f);
        add(5*width+h[8],0.14f);
        add(5*width+h[11],0.12f);
        add(5*width+h[15],0.10f);
        add(width*6+mask+1,.24f);
        if (!(flags&16384)) {
            add(6*width+(scramble(suffix[1])&mask),.56f);
            add(6*width+(scramble(suffix[2])&mask),.4f);
        }
    }
    void predict(int node, int evidence, int certainty, int longest, float *x) {
        row=node;
        const auto& out=labels[node];
        float a=dot(out.v,hidden)+out.bias;
        float b=dot(out.v,near)+out.bias;
        prediction=sigmoid[12288+std::clamp(int(a*1024),-12288,12288)]*(1.f/UNIT);
        float p=std::clamp(a,-10.f,10.f)*.25f;
        x[0]=p;
        x[1]=std::clamp(a-b,-6.f,6.f)*.25f;
        x[2]=evidence<2?p:0;
        x[3]=certainty?p:0;
        x[4]=longest>=3?p:0;
        x[5]=std::clamp(dot(out.v,inputs[0]->v),-6.f,6.f)*.25f;
        x[6]=a>0 ? .5f : -.5f;
        x[7]=std::clamp(a,-1.f,1.f);
    }
    void observe(int bit,float residual) {
        auto& out=labels[row];
        float error=float(bit)-prediction;
        if (flags&32768) error=error*.25f+residual*.75f;
        out.mass=std::min(32000.f,out.mass+error*error);
        float factor=alpha*error/std::sqrt(std::sqrt(out.mass));
        out.bias+=factor;
        for (int i=0;i<D;++i) {
            gradient[i]+=error*out.v[i];
            out.v[i]+=factor*hidden[i];
        }
    }
    void finish() {
        float norm=dot(gradient,gradient)/D;
        float scale=alpha/std::sqrt(1.f+12.f*norm);
        for (int j=0;j<used;++j) {
            auto& in=*inputs[j];
            in.mass=std::min(32000.f,in.mass+norm);
            float factor=scale*gains[j]/std::sqrt(std::sqrt(in.mass));
            for (int i=0;i<D;++i) in.v[i]+=factor*gradient[i];
        }
    }
};
