// A local sampled-softmax language model. Each lane supplies a recency list
// and states from the last time a word was seen. Learn a query and one
// key per token. The true key may join the gradient computation only AFTER
// the arithmetic decoder has consumed the complete token.
#pragma once
struct Retrieval {
    static constexpr int D=64, SPAN=2048, LIMIT=128, INPUTS_PER_QUERY=9;
    struct alignas(64) Vec { float v[D]{}; };
    struct Item {
        int id=0;
        float mass=0;
        float votes[12]{};
    };
    std::vector<Vec> source, target, previous;
    std::vector<float> source_mass, target_mass;
    std::vector<unsigned> clocks;
    Vec query{}, normed{};
    Item items[LIMIT+1]{};
    unsigned offsets[INPUTS_PER_QUERY]{};
    int path[LIMIT]{};
    int n=0, selected=0, size=0, lane=0;
    static constexpr float gain[INPUTS_PER_QUERY]={1,.69f,.46f,.31f,.20f,.17f,.13f,.41f,.25f};
    float temperature=.16f;
    float exp_table[4097]{};

    static float dot(const Vec& a, const Vec& b) {
        float z[8]{};
        for(int i=0;i<D;i+=8)
            for(int j=0;j<8;++j) z[j]+=a.v[i+j]*b.v[i+j];
        float result=0;
        for(float x:z) result+=x;
        return result;
    }
    float exponential(float x) const {
        return exp_table[2048+std::clamp(int(std::clamp(x,-8.f,8.f)*256),-2048,2048)];
    }
    void init(const Config& c) {
        size=1<<c.depth;
        target.resize(size);
        source.resize(size*6);
        previous.resize(SPAN*c.lanes);
        clocks.resize(c.lanes);
        source_mass.resize(source.size(),1.f);
        target_mass.resize(target.size(),1.f);
        uint32_t seed=98721;
        for(auto& key:target) {
            for(float& w:key.v) {
                seed=1664525*seed+1013904223;
                w=(float(seed>>16)-32768)*(.13f/32768.f);
            }
        }
        for(int i=0;i<4097;++i) exp_table[i]=std::exp((i-2048)/256.);
    }
    void begin(int index,const std::array<uint16_t,16>& ids,const Cache& cache) {
        lane=index;
        for(int k=0;k<4;++k) offsets[k]=k*size+ids[k];
        for(int k=4;k<7;++k) offsets[k]=4*size+ids[k];
        offsets[7]=5*size+ids[0]/8;
        offsets[8]=5*size+size/2+ids[1]/8;
        query={};
        for(int k=0;k<INPUTS_PER_QUERY;++k) {
            const auto& key=source[offsets[k]];
            for(int j=0;j<D;++j) query.v[j]+=key.v[j]*gain[k];
        }
        float norm=1.f/std::sqrt(.07f+dot(query,query));
        for(int j=0;j<D;++j) normed.v[j]=query.v[j]*norm;
        n=selected=std::min(cache.count,LIMIT);
        const auto& local=cache.local[lane];
        for(int i=0;i<n;++i) {
            const auto& c=cache.candidates[i];
            auto& item=items[i];
            item.id=c.id;
            path[i]=i;
            const auto& e=local.links[c.id+1];
            float tf=std::sqrt(float(e.freq));
            float recency=c.vote[0];
            float r=std::sqrt(.03f+c.vote[1]/tf);
            float score=dot(query,target[c.id]);
            float a=exponential(score);
            float b=0.f;
            if(local.clock-e.last<SPAN) {
                const auto& key=previous[lane*SPAN+((e.last-1)&(SPAN-1))];
                b=dot(normed,key);
            }
            float match=exponential(7.f*b);
            item.mass=a*tf;
            auto& v=item.votes;
            v[0]=a;
            v[1]=a*tf;
            v[2]=a*recency;
            v[3]=match*tf;
            v[4]=match*recency;
            v[5]=match*r;
            v[6]=a*r;
            v[7]=match*std::sqrt(a);
            v[8]=recency*exponential(11.f*b-4.f);
            v[9]=tf*std::sqrt(a);
            v[10]=tf*exponential(1.5f*score);
            v[11]=exponential(.5f*score+3.f*b)*std::sqrt(.01f+c.vote[5]);
        }
    }
    void features(unsigned shift,const float* gain_table,float *x) {
        float votes[2][12]{};
        for(int i=0;i<selected;++i) {
            auto& item=items[path[i]];
            auto* out=votes[(item.id>>shift)&1];
            for(int k=0;k<12;++k) out[k]+=item.votes[k];
        }
        for(int k=0;k<12;++k) {
            float a=votes[0][k],b=votes[1][k];
            float f=k<3?.7f:.4f;
            int p=std::clamp(int(32768.f*(b+f)/(a+b+2*f)+.5f),0,32768);
            x[k]=gain_table[p]-gain_table[32768-p];
            if (k<4) {
                x[k+12]=(a>b?-1.f:1.f)*std::min(1.f,std::abs(a-b)/(12.f+a+b));
            }
        }
    }
    void observe(unsigned shift,int bit) {
        int pos=0;
        for(int i=0;i<selected;++i) {
            int idx=path[i];
            if(int((items[idx].id>>shift)&1)==bit) path[pos++]=idx;
        }
        selected=pos;
    }
    void finish(unsigned id) {
        previous[lane*SPAN+(clocks[lane]++&(SPAN-1))]=normed;
        bool hit=selected>0;
        if(!hit) {
            items[n].id=id;
            items[n].mass=exponential(dot(query,target[id]));
            ++n;
        }
        float sum=0;
        for(int i=0;i<n;++i) sum+=items[i].mass;
        const float scale=temperature*(hit?1.f:.48f);
        Vec gradient{};
        for(int i=0;i<n;++i) {
            auto word=unsigned(items[i].id);
            float error=float(word==id)-items[i].mass/sum;
            auto& v=target[word];
            auto& mass=target_mass[word];
            mass=std::min(50000.f,mass+error*error);
            float update=scale*error/std::sqrt(std::sqrt(mass));
            for(int k=0;k<D;++k) {
                gradient.v[k]+=error*v.v[k];
                v.v[k]=std::clamp(v.v[k]+update*query.v[k],-3.f,3.f);
            }
        }
        float norm=dot(gradient,gradient)/D;
        float g=scale/std::sqrt(1+8*norm);
        for(int k=0;k<INPUTS_PER_QUERY;++k) {
            auto j=offsets[k];
            auto& v=source[j];
            auto& mass=source_mass[j];
            mass=std::min(50000.f,mass+norm);
            float update=g*gain[k]/std::sqrt(std::sqrt(mass));
            for(int p=0;p<D;++p)
                v.v[p]=std::clamp(v.v[p]+update*gradient.v[p],-3.f,3.f);
        }
    }
};
