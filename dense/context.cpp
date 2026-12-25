// Standalone CPU alternative. File symbols are little endian uint16_t.
#include "mix.hpp"
#include <cstring>
#include <string>
#include <ctime>

#include "range.hpp"
#include "costs.hpp"

int main(int argc, char** argv) {
    try {
        if (argc!=9 || (std::strcmp(argv[1],"c") && std::strcmp(argv[1],"d")))
            throw std::runtime_error("context c|d input output count depth lanes memory rate");
        bool enc = !std::strcmp(argv[1],"c");
        FILE* in=std::fopen(argv[2],"rb");
        FILE* out=std::fopen(argv[3],"wb");
        if (!in || !out) throw std::runtime_error("cannot open input/output");
        uint32_t n = std::stoul(argv[4]);
        int depth=std::stoi(argv[5]);
        Config config{depth, std::stoi(argv[6]), std::stoi(argv[7]), std::stoi(argv[8]), false};
#ifdef BRG_ONLINE_LSTM
        config.lstm=true;
#endif
        Mixer mixer(config);
        Range coder(enc ? out : in, enc);
        BitCosts costs(enc);
        double start=double(std::clock())/CLOCKS_PER_SEC;
        uint32_t startpos=0;
        if (getenv("BRG_PREDICTIONS") && enc) throw std::runtime_error("diagnostics only on decode");
        FILE* pred = getenv("BRG_PREDICTIONS") ? std::fopen(getenv("BRG_PREDICTIONS"),"wb") : nullptr;
        uint64_t hits=0;
        for (uint32_t t=0; t<n; ++t) {
            uint16_t value=0;
            if (enc && (std::fread(&value,2,1,in)!=1 || value>=(1<<depth)))
                throw std::runtime_error("invalid input token");
            mixer.begin(0);
            uint16_t restored=0, decision=0;
            for (int k=depth-1; k>=0; --k) {
                int p0=mixer.predict(UNIT/2);
                int bit=coder.code(p0,(value>>k)&1);
                costs.add(bit ? UNIT-p0 : p0);
                decision=(decision<<1)|(p0<UNIT/2);
                restored=(restored<<1)|bit;
                mixer.observe(bit);
            }
            if (!enc && std::fwrite(&restored,2,1,out)!=1)
                throw std::runtime_error("cannot write output");
            if (pred && std::fwrite(&decision,2,1,pred)!=1)
                throw std::runtime_error("cannot write preview");
            hits += restored==decision;
            costs.symbol();
            if ((t+1)%1000000==0 || t+1==n) {
                double now=double(std::clock())/CLOCKS_PER_SEC;
                auto bytes=ftell(coder.f);
                std::fprintf(stderr,"tokens=%u bytes=%ld bits_per_token=%.5f kS_s=%.3f path_hits=%llu\n",
                        t+1,bytes,8.*bytes/(t+1),(t+1-startpos)/(now-start+.000001)/1000,
                        (unsigned long long)hits);
                startpos=t+1; start=now;
            }
        }
        if (enc && std::getc(in)!=EOF) throw std::runtime_error("unexpected extra input");
        coder.end();
        costs.close();
        if (std::fclose(in) || std::fclose(out) || (pred && std::fclose(pred)))
            throw std::runtime_error("cannot flush files");
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr,"%s\n",e.what()); return 1;
    }
}
