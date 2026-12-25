// Online single-direction LSTM with hierarchical softmax. A lane accumulates
// gradients for a short unrolled segment. Updates only use IDs already coded.
// All state and optimizer buffers are rebuilt at the decoder.
#pragma once
template<unsigned D, unsigned K>
struct OnlineLSTM {
    static constexpr unsigned N=4*D;
    struct alignas(64) Word { float v[N]{}, ss[N]{}; };
    struct alignas(64) Output { float w[D]{}, ss[D]{}, bias=0, var=0; };
    struct Step {
        unsigned input=0;
        alignas(64) float before[D]{}, cell[D]{}, h[D]{}, old[D]{};
        alignas(64) float y[N]{}, grad[D]{}, act[D]{};
    };
    struct Lane {
        alignas(64) float hidden[D]{}, memory[D]{};
        Step seg[K];
        unsigned count=0;
    };
    struct alignas(64) Matrix { float a[D][N]{}; };
    std::unique_ptr<Matrix> weights,delta,var,velocity;
    std::vector<Lane> lanes;
    std::vector<Word> in;
    std::vector<Output> out;
    Lane *current=nullptr;
    Step *step=nullptr;
    Output *target=nullptr;
    const int16_t* sig=nullptr;
    float pred=.5f;
#if defined(BRG_ENSEMBLE) && defined(BRG_FEED)
    static constexpr float recurrent_lr=.010f, step_lr=.135f, residual=.98f;
    static constexpr float beta=.84f, decay=.9997f;
#else
    static constexpr float recurrent_lr=.015f, step_lr=.065f, residual=.7f;
    static constexpr float beta=.72f, decay=.9999f;
#endif
    unsigned updates=0;

    static float dot(const float* x,const float* y, unsigned n) {
        float sum[8]{};
        for(unsigned k=0;k<n;k+=8)
            for(unsigned j=0;j<8;++j) sum[j]+=x[k+j]*y[k+j];
        float z=0.f;
        for(float f:sum) z+=f;
        return z;
    }
    static void add(float * __restrict y,const float * __restrict x,float a) {
        for(unsigned j=0;j<N;++j) y[j]+=a*x[j];
    }
    float sigmoid(float z) const {
        return sig[12288+int(std::clamp(z,-12.f,12.f)*1024.f)]*(1.f/UNIT);
    }
    float tanh_fast(float z) const {return sigmoid(2*z)*2.f-1.f;}
    void init(const Config& cfg,const int16_t* table) {
        sig=table;
        auto alphabet=1u<<cfg.depth;
        lanes.resize(cfg.lanes);
        in.resize(alphabet);
        out.resize(alphabet);
        weights=std::make_unique<Matrix>();
        delta=std::make_unique<Matrix>();
        var=std::make_unique<Matrix>();
        velocity=std::make_unique<Matrix>();
        uint32_t seed=15369903;
        auto draw=[&]() {
            seed=1664525*seed+1013904223;
            return (float(seed>>16)-32768.f)*(1.f/32768);
        };
        float scale=1.15f/std::sqrt(float(D));
        for(auto& row:weights->a)
            for(float& x:row) x=draw()*scale;
        for(auto& word:in)
            for(unsigned j=0;j<N;++j) {
                word.v[j]=draw()*.12f+(j<D ? 1.f : 0.f);
                word.ss[j]=.01f;
            }
        for(auto& label:out) {
            for(float& x:label.w) x=draw()*.13f;
            for(float& x:label.ss) x=.04f;
            label.var=.01f;
        }
    }
    void begin(unsigned lane,unsigned prev) {
        current=&lanes[lane];
        auto& l=*current;
        step=&l.seg[l.count++];
        auto& s=*step;
        s.input=prev;
        std::copy_n(in[prev].v,N,s.y);
        std::copy_n(l.hidden,D,s.before);
        std::copy_n(l.memory,D,s.old);
        std::fill_n(s.grad,D,0.f);
        for(unsigned k=0;k<D;++k) add(s.y,weights->a[k],s.before[k]);
        for(unsigned i=0;i<D;++i) {
            float f=s.y[i]=sigmoid(s.y[i]);
            float u=s.y[i+D]=sigmoid(s.y[i+D]);
            float o=s.y[i+2*D]=sigmoid(s.y[i+2*D]);
            float a=s.y[i+3*D]=tanh_fast(s.y[i+3*D]);
            l.memory[i]=s.cell[i]=f*s.old[i]+u*a;
            s.act[i]=tanh_fast(s.cell[i]);
            l.hidden[i]=s.h[i]=o*s.act[i];
        }
    }
    void predict(unsigned row,const float* m,int longest,int evidence,int certain,float* x) {
        target=&out[row];
        auto& label=*target;
        float z=dot(label.w,step->h,D)+label.bias;
        pred=sigmoid(z);
        float p=std::clamp(z,-10.f,10.f)*.25f;
        float before=std::clamp(dot(label.w,step->before,D)+label.bias,-10.f,10.f)*.25f;
        x[0]=p;
        x[1]=before;
        x[2]=pred-.5f;
        x[3]=p-before;
        x[4]=p-m[160];
        x[5]=p-m[168];
        x[6]=std::clamp(z,-1.f,1.f);
        x[7]=std::abs(p);
        x[8]=evidence<=1?p:0;
        x[9]=certain?p:0;
        x[10]=longest>=3?p:0;
        x[11]=longest==1?p:0;
        x[12]=m[160]*p<0?p:0;
        x[13]=m[168]*p<0?p:0;
        x[14]=m[1]*p<0?p:0;
        x[15]=std::abs(p)>std::abs(m[1])?p:0;
    }
    void observe(int b,float mix_error) {
        auto& s=*step;
        auto& label=*target;
        float err=(float(b)-pred)*(1.f-residual)+mix_error*residual;
        float fact=step_lr*err;
        for(unsigned k=0;k<D;++k) {
            s.grad[k]+=err*label.w[k];
            float v=s.h[k];
            float q=err*v;
            label.ss[k]=.9999f*label.ss[k]+q*q;
            label.w[k]+=fact*v/std::sqrt(label.ss[k]+.001f);
        }
        label.var=label.var*.9999f+err*err;
        label.bias+=fact/std::sqrt(label.var+.001f);
    }
    void finish() {
        if(current->count<K) return;
        current->count=0;
        ++updates;
        alignas(64) float carried[D]{}, memory[D]{}, dy[N];
        for(unsigned t=K;t>0;--t) {
            auto& s=current->seg[t-1];
            auto& word=in[s.input];
            for(unsigned k=0;k<D;++k) {
                float f=s.y[k], u=s.y[k+D], o=s.y[k+2*D], a=s.y[k+3*D];
                float dh=std::clamp(carried[k]+s.grad[k],-6.f,6.f);
                float dc=std::clamp(memory[k]+dh*o*(1.f-s.act[k]*s.act[k]),-6.f,6.f);
                dy[k]=dc*s.old[k]*f*(1.f-f);
                dy[k+D]=dc*a*u*(1.f-u);
                dy[k+2*D]=dh*s.act[k]*o*(1.f-o);
                dy[k+3*D]=dc*u*(1.f-a*a);
                memory[k]=dc*f;
            }
            for(unsigned k=0;k<D;++k) {
                carried[k]=dot(weights->a[k],dy,N);
                add(delta->a[k],dy,s.before[k]);
            }
            for(unsigned k=0;k<N;++k) {
                float a=dy[k];
                word.ss[k]=.9999f*word.ss[k]+a*a;
                word.v[k]+=step_lr*a/std::sqrt(.001f+word.ss[k]);
            }
        }
        const float lr=recurrent_lr*std::clamp(1.5f/std::sqrt(1.f+updates*.000002f),.5f,1.f);
        for(unsigned k=0;k<D;++k) {
            for(unsigned j=0;j<N;++j) {
                float grad=delta->a[k][j];
                float& v=var->a[k][j];
                float& m=velocity->a[k][j];
                v=decay*v+grad*grad;
                m=beta*m+(1.f-beta)*grad;
                weights->a[k][j]+=lr*m/std::sqrt(.08f+v);
                delta->a[k][j]=0;
            }
        }
    }
};
