// Residual feed-forward prediction from multiple embeddings of trailing
// substrings. Keep separate gradients and apply updates only after observing
// the complete path of the current symbol.
#pragma once
template<int D,int RATE>
struct Feedforward {
    static constexpr int N=16;
    struct alignas(64) Row {
        float w[D]{}, v[D]{};
    };
    std::vector<Row> factors,output;
    Row *inputs[N]{};
    Row *out=nullptr;
    const int16_t* sig=nullptr;
    int size=0,used=0,mask=0;
    alignas(64) float h[D],left[D],right[D],gradient[D];
    static constexpr float lr=RATE*.001f;
    float guess=0;
    float scale[N]{};
    void init(const Config& c,const int16_t* sigmoid) {
        sig=sigmoid;
        size=1<<c.depth;
        mask=(1<<std::min(18,c.memory-6))-1;
        factors.resize(size*10+mask+1);
        output.resize(size);
        uint32_t seed=420816;
        for(auto& row:output) for(float& w:row.w) {
            seed=1664525*seed+1013904223;
            w=(int(seed>>16)-32768)*(.09f/32768.f);
        }
    }
    void add(int index,float weight,bool key) {
        auto& f=factors[index];
        inputs[used]=&f;
        scale[used++]=weight;
        auto* dst=key?left:right;
        for(int i=0;i<D;++i) dst[i]+=weight*f.w[i];
    }
    void begin(const std::array<uint16_t,16>& a,const uint64_t* seq) {
        used=0;
        std::fill_n(gradient,D,0.f);
        std::fill_n(left,D,0.f);
        std::fill_n(right,D,0.f);
        add(a[0],1,true);
        add(size+a[1],.61f,true);
        add(2*size+(a[0]>>3),.39f,true);
        add(2*size+size/2+(a[1]>>4),.22f,true);
        add(3*size+a[1],.66f,false);
        add(4*size+a[2],.58f,false);
        add(5*size+a[3],.50f,false);
        add(6*size+a[4],.40f,false);
        add(7*size+a[5],.32f,false);
        add(7*size+a[6],.28f,false);
        add(8*size+a[7],.24f,false);
        add(8*size+a[9],.20f,false);
        add(8*size+a[13],.16f,false);
        add(10*size+(scramble(seq[1])&mask),.70f,false);
        add(10*size+(scramble(seq[2])&mask),.48f,false);
        add(10*size+(scramble(8192*a[0]+a[2])&mask),.36f,false);
        if(used!=N) throw std::logic_error("wrong projection count");
        for(int i=0;i<D;++i) {
            float l=left[i],r=right[i];
            l=left[i]=l/(1.f+std::abs(l));
            r=right[i]=r/(1.f+std::abs(r));
            h[i]=l+r+2.f*l*r;
        }
    }
    void predict(int node,int longest,int evidence,int certain,const float* features,float* x) {
        out=&output[node];
        float z=Blend::dot<D>(out->w,h);
        guess=sig[12288+std::clamp(int(z*1024),-12288,12288)]*(1.f/UNIT);
        float p=std::clamp(z,-10.f,10.f)*.25f;
        x[0]=p;
        x[1]=std::abs(p);
        x[2]=guess-.5f;
        x[3]=p-features[168];
        x[4]=p-features[160];
        x[5]=p*(longest<2);
        x[6]=p*(longest>=3);
        x[7]=p*(evidence<2);
        x[8]=p*(certain>0);
        x[9]=p*(features[168]*p<0);
        x[10]=p*(features[160]*p<0);
        x[11]=p*(features[1]*p<0);
        x[12]=p*(std::abs(features[1])>.6f);
        x[13]=std::clamp(z,-1.f,1.f);
        x[14]=std::clamp(Blend::dot<D>(out->w,left),-8.f,8.f)*.25f;
        x[15]=std::clamp(Blend::dot<D>(out->w,right),-8.f,8.f)*.25f;
    }
    void observe(int bit,float residual) {
        float e=.18f*(bit-guess)+.82f*residual;
        for(int i=0;i<D;++i) {
            gradient[i]+=out->w[i]*e;
            float d=e*h[i];
            out->v[i]=.9998f*out->v[i]+d*d;
            out->w[i]+=lr*d/std::sqrt(.02f+out->v[i]);
        }
    }
    void finish() {
        for(int i=0;i<D;++i) {
            float l=left[i],r=right[i];
            float a=gradient[i]*(1.f-std::abs(l))*(1.f-std::abs(l));
            float b=gradient[i]*(1.f-std::abs(r))*(1.f-std::abs(r));
            left[i]=a*(1.f+2.f*r);
            right[i]=b*(1.f+2.f*l);
        }
        for(int j=0;j<N;++j){
            Row& row=*inputs[j];
            const float* vec=j<4?left:right;
            for(int i=0;i<D;++i){
                float d=vec[i]*scale[j];
                row.v[i]=.9998f*row.v[i]+d*d;
                row.w[i]+=lr*d/std::sqrt(.04f+row.v[i]);
            }
        }
    }
};
