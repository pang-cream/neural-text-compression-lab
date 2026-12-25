// General categorical bits-back. Vocabulary permutations are transmitted
// once. Selector priors depend only on the group and cost one byte per tree
// per group. After the chosen tree recovers the token, all other trees can
// learn from it in parallel. The posterior returns the selector information.
#pragma once
struct Ensemble {
    static constexpr int MAX=8;
    using Odds=std::array<double,MAX>;
    struct CDF {
        unsigned end[MAX+1]{};
        // Reserve one tick per category, then round cumulative probabilities.
        void set(int k,const Odds& mass) {
            double total=0,partial=0;
            for(int i=0;i<k;++i) total+=mass[i];
            require(total>0 && std::isfinite(total),"invalid ensemble likelihood");
            double scale=(back::UNIT-k)/total;
            for(int i=1;i<k;++i) {
                partial+=mass[i-1];
                end[i]=i+unsigned(partial*scale+.5);
            }
            end[k]=back::UNIT;
        }
        unsigned freq(int i) const {return end[i+1]-end[i];}
        void load(int k,const uint8_t* data) {
            Odds x{};
            for (int i=0;i<k;++i) x[i]=1+data[i];
            set(k,x);
        }
        int pop(Rans& coder) const {
            unsigned slot=coder.state&(back::UNIT-1);
            int j=0;
            while(slot>=end[j+1]) ++j;
            coder.advance(end[j],freq(j));
            return j;
        }
        void push(Rans& coder,int label) const {coder.emit(end[label],freq(label));}
    };
    const Setup& c;
    int k;
    std::vector<uint16_t> forward[MAX],reverse[MAX];
    std::vector<Path> paths[MAX];
    Bytes weights;
    static std::string file(int j,const std::string& name) {
        return std::to_string(j)+"/"+name;
    }
    explicit Ensemble(const Setup& cfg):c(cfg),k(setting("BRG_TREES",0)) {
        require(k>=3 && k<=MAX && !c.gpu,"supported range is 3..8 single-lane CPU trees");
        weights.resize(k*c.groups());
        for(int j=0;j<k;++j) {
            forward[j].resize(c.alphabet);
            reverse[j].resize(c.alphabet);
            File perm(file(j,"mapping").c_str());
            perm.read(forward[j].data(),2*c.alphabet);
            perm.end();
            Bytes seen(c.alphabet);
            for(int i=0;i<c.alphabet;++i) {
                int v=forward[j][i];
                require(v<c.alphabet && !seen[v] && ((j && i<c.cutoff) || v==i),
                        "invalid ensemble permutation");
                seen[v]=1;
                reverse[j][v]=i;
            }
        }
    }
    // Optimize one concave mixture likelihood using pairwise transfers of
    // weight. This search is encoder-only. All priors are actually stored.
    void choose(const std::vector<Odds>& scores,uint8_t* dest) const {
        Odds w{},g{};
        for(int i=0;i<k;++i) w[i]=1./k;
        std::vector<double> inv(scores.size());
        for(int round=0;round<36;++round) {
            g={};
            for(size_t t=0;t<scores.size();++t) {
                const auto& row=scores[t];
                double sum=0;
                for(int i=0;i<k;++i) sum+=w[i]*row[i];
                double v=inv[t]=1./sum;
                for(int i=0;i<k;++i) g[i]+=row[i]*v;
            }
            int a=-1,b=0;
            for(int i=0;i<k;++i) {
                if(w[i]>1.e-9 && (a<0 || g[i]<g[a])) a=i;
                if(g[i]>g[b]) b=i;
            }
            if(g[b]-g[a]<scores.size()*1.e-6) break;
            double curv=0;
            for(size_t t=0;t<scores.size();++t) {
                double d=(scores[t][b]-scores[t][a])*inv[t];
                curv+=d*d;
            }
            double amt=std::min(w[a],.9*(g[b]-g[a])/(curv+1.e-24));
            w[a]-=amt;
            w[b]+=amt;
        }
        double factor=256. / *std::max_element(w.begin(),w.begin()+k);
        for(int i=0;i<k;++i) dest[i]=uint8_t(std::clamp(int(w[i]*factor+.5),1,256)-1);
    }
    double conditional(const Odds& mass,const CDF& prior,CDF& posterior) const {
        Odds weighted{};
        double total=0;
        for(int j=0;j<k;++j) {
            weighted[j]=mass[j]*prior.freq(j);
            total+=weighted[j];
        }
        posterior.set(k,weighted);
        return total*(1./back::UNIT);
    }
    void pack_many() {
        for(int t=0;t<k;++t) {
            paths[t].resize(c.count);
            File input(file(t,"first.path").c_str());
            input.read(paths[t].data(),sizeof(Path)*c.count);
            input.end();
        }
        bool suffix=false;
        for(int t=0;t<c.count;++t) {
            int id=paths[0][t].id;
            require(id<c.alphabet && (!suffix || id<256),"invalid primary ID");
            for(int j=0;j<k;++j) {
                const Path& line=paths[j][t];
                require(line.id==(suffix?id:forward[j][id]),"inconsistent input to ensemble");
                for(int h=0;h<c.depth;++h)
                    require(line.prob[h]>0 && line.prob[h]<back::UNIT,"invalid binary probability");
            }
            suffix=id>=c.cutoff;
        }
        require(!suffix,"missing last suffix");
        Rans coder;
        CDF prior,post;
        Odds loss{};
        double total=0;
        std::vector<float> costs;
        if(setting("BRG_COSTS",0)) costs.resize(c.count);
        for(int group=int(c.groups());group-->0;) {
            unsigned start=unsigned(group)*back::GROUP;
            unsigned n=std::min(back::GROUP,unsigned(c.count)-start);
            std::vector<Odds> rows(n);
            for(unsigned i=0;i<n;++i) for(int j=0;j<k;++j) {
                double p=paths[j][start+i].mass(c.depth);
                rows[i][j]=p;
                loss[j]-=std::log2(p);
            }
            auto* stored=weights.data()+k*group;
            choose(rows,stored);
            prior.load(k,stored);
            for(unsigned i=n;i-->0;) {
                double bits=-std::log2(conditional(rows[i],prior,post));
                total+=bits;
                if(!costs.empty()) costs[start+i]=float(bits);
                int selected=post.pop(coder);
                paths[selected][start+i].push(coder,c.depth);
                prior.push(coder,selected);
            }
        }
        File archive("payload","wb");
        archive.write(weights.data(),weights.size());
        coder.write(archive.fp);
        archive.close();
        if(!costs.empty()) {
            File out("costs","wb");
            out.write(costs.data(),costs.size()*sizeof(float));
            out.close();
        }
        for(int t=0;t<c.count;++t) {
            if(t%back::GROUP==0) prior.load(k,weights.data()+k*(t/back::GROUP));
            int index=prior.pop(coder);
            paths[index][t].verify(coder,c.depth);
            Odds mass{};
            for(int j=0;j<k;++j) mass[j]=paths[j][t].mass(c.depth);
            conditional(mass,prior,post);
            post.push(coder,index);
        }
        coder.check();
        std::printf("{\"individual_bits\":[");
        for(int j=0;j<k;++j) std::printf("%s%.6f",j?",":"",loss[j]);
        std::printf("],\"mixture_bits\":%.6f,\"prior_bytes\":%zu,"
                    "\"state_bytes\":8,\"seed_bytes\":16}\n",total,weights.size());
    }
    void decode_many() {
        File input("payload"),out("decoded.ids","wb");
        size_t n=input.size();
        require(n>=8+weights.size(),"invalid ensemble framing");
        input.read(weights.data(),weights.size());
        Rans coder;
        coder.read(input.fp,n-weights.size());
        input.end();
        CDF prior,post;
        std::unique_ptr<Tree> models[MAX];
        for(int i=0;i<k;++i) models[i]=std::make_unique<Tree>(c,i,file(i,"first.types").c_str());
        int threads=std::clamp(setting("BRG_WORKERS",1),1,k-1);
        bool suffix=false;
        for(int t=0;t<c.count;++t) {
            if(t%back::GROUP==0) prior.load(k,weights.data()+k*(t/back::GROUP));
            int chosen=prior.pop(coder);
            Path line=models[chosen]->consume(coder,true,0);
            uint16_t id=suffix?line.id:reverse[chosen][line.id];
            require(!suffix || id<256,"invalid escaped symbol");
            Odds mass{};
            mass[chosen]=line.mass(c.depth);
            // The omitted branch already consumed rANS. Other branches
            // receive a known ID and never read or update the shared coder.
            #pragma omp parallel for schedule(static) num_threads(threads) if(threads>1)
            for(int worker=0;worker<k-1;++worker) {
                int branch=worker+(worker>=chosen);
                int mapped=suffix?id:forward[branch][id];
                Path row=models[branch]->consume(coder,false,mapped);
                mass[branch]=row.mass(c.depth);
            }
            conditional(mass,prior,post);
            post.push(coder,chosen);
            out.write(&id,2);
            suffix=id>=c.cutoff;
            progress(t+1,c.count,"ensemble");
        }
        require(!suffix,"missing last suffix");
        coder.check();
        out.close();
    }
};
