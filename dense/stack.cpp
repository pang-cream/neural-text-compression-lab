// Mix two vocabularies without converting a truncated branch probability
// into a fictitious distribution. Encoder scratch paths and decoder model
// sockets have separate entry points; only decode() opens the rANS input.
#include "mix.hpp"
#include "stack_ans.hpp"
#include "trace_input.hpp"
#include <cstring>
#include <string>
#include <sys/socket.h>

namespace {
using back::require;
using back::Path;
using back::Mass;
using back::Rans;
using back::Bytes;
using dense::setting;
using dense::Mixer;

struct File {
    FILE* fp;
    explicit File(const char* name,const char* mode="rb"):fp(std::fopen(name,mode)) {
        require(fp,"cannot open stack component");
    }
    File(const File&)=delete;
    ~File() { if(fp) std::fclose(fp); }
    void close() {
        int rc=std::fclose(fp); fp=nullptr;
        require(rc==0,"failed to close stack component");
    }
    void write(const void* data,size_t n) {
        require(std::fwrite(data,1,n,fp)==n,"stack write failure");
    }
    void read(void* data,size_t n) {
        require(!n || std::fread(data,1,n,fp)==n,"short stack component");
    }
    size_t size() const {
        require(std::fseek(fp,0,SEEK_END)==0,"stack input is not seekable");
        long pos=std::ftell(fp);
        require(pos>=0 && std::fseek(fp,0,SEEK_SET)==0,"invalid stack component length");
        return size_t(pos);
    }
    void end() const {require(std::getc(fp)==EOF && !std::ferror(fp),"trailing stack data");}
};

struct Setup {
    int depth=setting("BRG_DEPTH",0);
    int count=setting("BRG_COUNT",0);
    int block=setting("BRG_BLOCK",0);
    int lanes=block?64:1;
    int alphabet=0,cutoff=0;
    bool gpu=block>0;
    Setup() {
        require(count>0 && depth>=9 && depth<=13 && block>=0 && block%64==0,
                "invalid dual tree dimensions");
        alphabet=1<<depth;
        cutoff=alphabet-64;
    }
    unsigned groups() const {return (unsigned(count)+back::GROUP-1)/back::GROUP;}
    std::unique_ptr<Mixer> model(unsigned k,const char* types=nullptr) const {
        bool lstm=setting("BRG_LSTM",0);
        require(!gpu || !lstm,"overlapping expert features");
        if(!types) types=k?"second.types":"first.types";
        require(setenv("BRG_DIRECT_CLASSES",types,1)==0,
                "cannot configure vocabulary");
        dense::Config c{depth,lanes,setting("BRG_MEMORY",26),setting("BRG_RATE",1),
                        gpu,setting("BRG_FEATURES",0),gpu && !k,lstm};
        return std::make_unique<Mixer>(c);
    }
};

struct Mapping {
    const Setup& c;
    std::vector<uint16_t> forward,reverse;
    Bytes boundary,tail;
    explicit Mapping(const Setup& cfg):c(cfg),forward(c.alphabet),reverse(c.alphabet),
        boundary(c.gpu?size_t((uint64_t(c.count)+c.block-1)/c.block)*64:0),tail(c.lanes) {
        File input("mapping");
        input.read(forward.data(),forward.size()*2);
        input.read(boundary.data(),boundary.size());
        input.end();
        Bytes seen(c.alphabet);
        for(int i=0;i<c.alphabet;++i) {
            unsigned v=forward[i];
            require(v<unsigned(c.alphabet) && !seen[v] && (i<c.cutoff || v==unsigned(i)),
                    "invalid mapping or modified escape ID");
            reverse[v]=i;
            seen[v]=1;
        }
        for(auto flag:boundary) require(flag<=1,"invalid lane boundary");
    }
    // Distribution order uses 64 interleaved streams per NNCP block.
    // A lane can start on the second half of an escape. Its first suffix
    // flag is included in the archive; all subsequent flags are causal.
    uint16_t other(int pos,int id,bool to_primary) {
        unsigned lane=pos%c.lanes;
        if (c.gpu && pos%c.block<c.lanes) tail[lane]=boundary[(pos/c.block)*64+lane];
        require(id>=0 && id<c.alphabet && (!tail[lane] || id<256),"bad tail symbol");
        unsigned mapped=tail[lane]?id:(to_primary?reverse[id]:forward[id]);
        tail[lane]=id>=c.cutoff;
        return mapped;
    }
};

void progress(int pos,int n,const char* phase) {
    if (pos%1000000==0 || pos==n) {
        std::fprintf(stderr,"%s tokens=%d total=%d\n",phase,pos,n);
        std::fflush(stderr);
    }
}

// A greedy walk hits the true symbol iff every decision on its true path
// takes the more probable child. After the first miss none of the remaining
// truth-conditioned bits can turn that event into a hit. Ties go left.
struct Quality {
    unsigned done=0,hits=0;
    double nll=0;
    void add(const Path& line,const Setup& cfg,unsigned tree) {
        bool follows=true;
        for(int i=0;i<cfg.depth;++i) {
            int bit=(line.id>>(cfg.depth-1-i))&1;
            follows&=bit==int(line.prob[i]<back::UNIT/2);
        }
        hits+=follows;
        nll-=std::log(line.mass(cfg.depth));
        ++done;
        if(done%back::GROUP==0 || done==unsigned(cfg.count)) {
            std::fprintf(stderr,"branch=%u symbols=%u greedy_hits=%u nll=%.8f\n",tree,done,hits,nll);
        }
    }
};

// GPU compression reuses probabilities previously produced in encoding
// order. CPU compression reads only the requested symbol list.
void measure(const Setup& c,unsigned tree,const char* src,const char* companion) {
    bool pair=c.gpu && !tree;
    require(bool(companion)==pair,"unexpected number of probability sources");
    auto model=c.model(tree);
    File in(src), output(tree?"second.path":"first.path","wb");
    Input input{setting("BRG_FOLLOW",0)!=0};
    std::unique_ptr<File> peer;
    if (pair) peer=std::make_unique<File>(companion);
    auto header=[&](FILE* f) {
        uint32_t h[3];
        input.read(f,h,sizeof(h));
        require(h[0]==0x31435254 && h[2]==unsigned(c.alphabet),"wrong trace alphabet");
    };
    if (c.gpu) header(in.fp);
    if (pair) header(peer->fp);
    uint16_t a[16]{}, b[16]{};
    Quality quality;
    size_t bytes=c.gpu?2*(c.depth+2):2;
    for(int t=0;t<c.count;++t) {
        input.read(in.fp,a,bytes);
        require(a[0]<c.alphabet && a[1]<c.alphabet,"invalid source or prediction");
        model->begin(a[1]);
        if (pair) {
            input.read(peer->fp,b,bytes);
            require(a[0]==b[0] && b[1]<c.alphabet,"peer trace alignment");
            model->peer(b[1]);
        }
        Path line;
        line.id=a[0];
        for(int i=0;i<c.depth;++i) {
            int p=c.gpu?a[i+2]:back::UNIT/2, q=pair?b[i+2]:back::UNIT/2;
            require(p>0 && p<int(back::UNIT) && q>0 && q<int(back::UNIT),"invalid trace probability");
            line.prob[i]=pair?model->predict_pair(p,q):model->predict(p);
            model->observe((line.id>>(c.depth-1-i))&1);
        }
        quality.add(line,c,tree);
        output.write(&line,sizeof(line));
        progress(t+1,c.count,"model");
    }
    output.close();
    std::fprintf(stderr,"trace_idle_s=%.6f\n",input.idle);
}

void pack(const Setup& c) {
    std::vector<Path> a(c.count),b(c.count);
    auto read_paths=[](const char* name,std::vector<Path>& rows) {
        File f(name);
        f.read(rows.data(),rows.size()*sizeof(Path));
        f.end();
    };
    read_paths("first.path",a); read_paths("second.path",b);
    Mapping map(c);
    std::vector<Mass> mass(c.count);
    for(int i=0;i<c.count;++i) {
        require(map.other(i,a[i].id,false)==b[i].id,"the two trees code different texts");
        for(int j=0;j<c.depth;++j)
            require(a[i].prob[j]>0 && a[i].prob[j]<back::UNIT &&
                    b[i].prob[j]>0 && b[i].prob[j]<back::UNIT,"invalid mixture path");
        mass[i]={a[i].mass(c.depth),b[i].mass(c.depth)};
    }
    Bytes weights(c.groups());
    for(unsigned k=0;k<weights.size();++k) {
        unsigned start=k*back::GROUP, n=std::min(back::GROUP,unsigned(c.count)-start);
        weights[k]=back::choose(mass.data()+start,n);
    }
    Rans coder;
    for(int i=c.count;i-->0;) {
        unsigned prior=back::prior(weights[i/back::GROUP]);
        int index=coder.pop(mass[i].posterior(prior));
        (index?b[i]:a[i]).push(coder,c.depth);
        coder.push(index,prior);
    }
    File payload("payload","wb");
    payload.write(weights.data(),weights.size());
    coder.write(payload.fp);
    payload.close();
    // First verify the entropy layer. Full reconstruction will also
    // regenerate both prediction paths in another process.
    std::unique_ptr<File> costs;
    if (setting("BRG_COSTS",0)) costs=std::make_unique<File>("costs","wb");
    double first=0,second=0,joint=0;
    for(int i=0;i<c.count;++i) {
        unsigned prior=back::prior(weights[i/back::GROUP]);
        int index=coder.pop(prior);
        (index?b[i]:a[i]).verify(coder,c.depth);
        coder.push(index,mass[i].posterior(prior));
        double bits=-std::log2(mass[i].mix(prior));
        first-=std::log2(mass[i].a); second-=std::log2(mass[i].b); joint+=bits;
        if (costs) {
            float v=float(bits);
            costs->write(&v,sizeof(v));
        }
    }
    coder.check();
    if (costs) costs->close();
    std::printf("{\"first_bits\":%.6f,\"second_bits\":%.6f,\"mixture_bits\":%.6f,"
                "\"prior_bytes\":%u,\"state_bytes\":8,\"seed_bytes\":16}\n",
                first,second,joint,c.groups());
}

struct Forecast {
    int socket=-1;
    std::vector<float> values;
    int top=0;
    void open(int fd,int alphabet) {
        require(fd>=0,"missing probability channel");
        socket=fd;
        values.resize(alphabet);
    }
    void receive() {
        ssize_t n=ssize_t(values.size()*sizeof(float));
        require(recv(socket,values.data(),n,MSG_TRUNC)==n,"invalid model response");
        top=int(std::max_element(values.begin(),values.end())-values.begin());
    }
    void confirm(uint16_t id) const {
        require(send(socket,&id,sizeof(id),MSG_NOSIGNAL)==sizeof(id),"model closed its input");
    }
    // Same independent double sums and rounding as the encoder in trace.cpp.
    int conditional(int off,int half) const {
        double a=0,b=0;
        for(int j=0;j<half;++j) {
            a+=values[off+j]; b+=values[off+half+j];
        }
        return a+b>0 ? std::clamp(int(a*back::UNIT/(a+b)+.5),1,int(back::UNIT)-1)
                     : back::UNIT/2;
    }
};

struct Tree {
    const Setup& c;
    std::unique_ptr<Mixer> model;
    Forecast first,second;
    bool paired;
    unsigned label;
    Quality quality;
    explicit Tree(const Setup& cfg,unsigned branch,const char* types=nullptr):
                                           c(cfg),model(cfg.model(branch,types)),
                                                 paired(cfg.gpu && !branch),label(branch) {}
    Path consume(Rans& stack,bool selected,int supplied) {
        // With a supplied symbol the other branch has already inverted rANS.
        // The worker sends its forecasts before accepting this ID, so the
        // forecast bytes are already immutable. Let the CUDA processes train
        // on that symbol while we update the corresponding CPU context.
        if(c.gpu) {
            first.receive();
            if(!selected) first.confirm(supplied);
        }
        model->begin(first.top);
        if(paired) {
            second.receive();
            if(!selected) second.confirm(supplied);
            model->peer(second.top);
        }
        int id=0;
        Path result;
        for(int k=0;k<c.depth;++k) {
            int half=c.alphabet>>(k+1);
            int p=c.gpu?first.conditional(id,half):back::UNIT/2;
            unsigned prob=paired?model->predict_pair(p,second.conditional(id,half)):model->predict(p);
            result.prob[k]=prob;
            unsigned bit=selected?stack.pop(prob):unsigned(bool(supplied&half));
            model->observe(bit);
            id+=int(bit)*half;
        }
        result.id=id;
        if(selected && c.gpu) first.confirm(id);
        if(selected && paired) second.confirm(id);
        quality.add(result,c,label);
        return result;
    }
};

void decode(const Setup& c) {
    File input("payload"), output("decoded.ids","wb");
    Bytes weights(c.groups());
    size_t len=input.size();
    require(len>=weights.size()+8,"missing selector priors or rANS state");
    input.read(weights.data(),weights.size());
    Rans coder;
    coder.read(input.fp,len-weights.size());
    input.end();
    Mapping map(c);
    Tree left(c,0), right(c,1);
    std::unique_ptr<File> guesses;
    if(c.gpu) {
        left.first.open(setting("BRG_FD_0",-1),c.alphabet);
        left.second.open(setting("BRG_FD_1",-1),c.alphabet);
        right.first.open(setting("BRG_FD_2",-1),c.alphabet);
        if(setting("BRG_SAMPLES",0)) guesses=std::make_unique<File>("pred.bin","wb");
    }
    for(int t=0;t<c.count;++t) {
        unsigned prior=back::prior(weights[t/back::GROUP]);
        int index=coder.pop(prior);
        Path a,b;
        if (!index) {
            a=left.consume(coder,true,0);
            b=right.consume(coder,false,map.other(t,a.id,false));
        } else {
            b=right.consume(coder,true,0);
            a=left.consume(coder,false,map.other(t,b.id,true));
        }
        Mass m{a.mass(c.depth),b.mass(c.depth)};
        coder.push(index,m.posterior(prior));
        output.write(&a.id,2);
        if(guesses) {
            const uint16_t tops[]={uint16_t(left.first.top),uint16_t(left.second.top),
                                   uint16_t(right.first.top)};
            guesses->write(tops,sizeof(tops));
        }
        progress(t+1,c.count,"decoding");
    }
    coder.check();
    output.close();
    if(guesses) guesses->close();
}
#ifdef BRG_ENSEMBLE
#include "ensemble.hpp"
#endif
}

int main(int argc,char** argv) {
    try {
        Setup c;
        require(argc>=2,"specify measure, pack or decode");
        std::string job=argv[1];
        if (job=="measure" && (argc==4 || argc==5)) {
            int tree=std::stoi(argv[2]);
            require(tree==0 || tree==1,"invalid tree number");
            measure(c,tree,argv[3],argc==5?argv[4]:nullptr);
        } else if (job=="pack" && argc==2) {
            pack(c);
        } else if (job=="decode" && argc==2) {
            decode(c);
#ifdef BRG_ENSEMBLE
        } else if(argc==2 && (job=="pack-many" || job=="decode-many")) {
            Ensemble multi(c);
            if (job=="pack-many") multi.pack_many();
            else multi.decode_many();
#endif
        } else throw std::runtime_error("invalid stack command");
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr,"stack error: %s\n",e.what());
        return 1;
    }
}
