// Recode a live Transformer encoder's probability trace with a new mixer.
// Only the NNCP model description and the new arithmetic stream are delivered.
#include "mix.hpp"
#include "costs.hpp"
#include <string>
#include <sys/types.h>
#include <ctime>
#include "trace_input.hpp"
extern "C" {
using BOOL = int;
#include "arith.h"
}
static void write_bytes(void* f, const uint8_t* data, size_t size) {
    if (fwrite(data,1,size,(FILE*)f)!=size) throw std::runtime_error("cannot write replay");
}

int main(int argc, char** argv) {
    try {
        if (argc!=6)
            throw std::runtime_error("replay trace.bin output.bin mix.bin count plain|mix|follow");
        FILE* input=fopen(argv[1],"rb");
        FILE* original=fopen(argv[2],"rb");
        FILE* output=fopen(argv[3],"wb");
        if (!input || !original || !output) throw std::runtime_error("missing input or output");
        uint32_t count=std::stoul(argv[4]);
        Input stream{std::string(argv[5])=="follow"};
        bool use=stream.follow || std::string(argv[5])=="mix";
        if (!use && std::string(argv[5])!="plain") throw std::runtime_error("invalid replay mode");
        uint32_t header[3];
        stream.read(input,header,sizeof(header));
        if (header[0]!=0x31435254 || header[1]>65536)
            throw std::runtime_error("unexpected trace format");
        int depth=dense::log2floor(header[2]);
        if ((1u<<depth)!=header[2] || depth<8 || depth>13)
            throw std::runtime_error("invalid alphabet");
        uint8_t buf[65536];
        stream.read(original,buf,header[1]);
        write_bytes(output,buf,header[1]);
        fclose(original);
        PutBitState pb;
        put_bit_init(&pb,buf,sizeof(buf),write_bytes,output);
        auto* mixer=use?&context_mixer(depth):nullptr;
#ifdef BRG_DUET
        FILE* peer=nullptr;
        uint16_t extra[17]{};
        if (use) {
            auto name=std::getenv("BRG_PEER_TRACE");
            peer=name?fopen(name,"rb"):nullptr;
            uint32_t aux[3];
            if (!peer) throw std::runtime_error("missing secondary probability trace");
            stream.read(peer,aux,sizeof(aux));
            if (header[0]!=aux[0] || header[2]!=aux[2])
                throw std::runtime_error("invalid secondary probability trace");
        }
#endif
        BitCosts costs(true);
        uint16_t fields[17];
        double t0=double(std::clock())/CLOCKS_PER_SEC;
        for (uint32_t j=0; j<count; ++j) {
            stream.read(input,fields,2*(depth+2));
            if (mixer) mixer->begin(fields[1]);
#ifdef BRG_DUET
            if (mixer) {
                stream.read(peer,extra,2*(depth+2));
                if (extra[0]!=fields[0])
                    throw std::runtime_error("misaligned secondary probability trace");
                mixer->peer(extra[1]);
            }
#endif
            for (int k=0; k<depth; ++k) {
                int p=fields[k+2], bit=(fields[0]>>(depth-1-k)) & 1;
                if (p<1 || p>=dense::UNIT) throw std::runtime_error("invalid probability");
#ifdef BRG_DUET
                if (mixer) {
                    int q=extra[k+2];
                    if (q<1 || q>=dense::UNIT) throw std::runtime_error("invalid secondary probability");
                    p=mixer->predict_pair(p,q);
                }
#else
                if (mixer) p=mixer->predict(p);
#endif
                put_bit(&pb,p,bit);
                costs.add(bit ? dense::UNIT-p : p);
                if (mixer) mixer->observe(bit);
            }
            costs.symbol();
            if ((j+1)%1000000==0 || j+1==count) {
                int64_t bits=put_bit_get_bit_count(&pb);
                auto sec=double(std::clock())/CLOCKS_PER_SEC-t0;
                fprintf(stderr,"tokens=%u bits_per_token=%.6f kS_s=%.3f\n",
                        j+1,double(bits)/(j+1),(j+1)/(sec+.000001)/1000);
            }
        }
        put_bit_flush(&pb);
        if (stream.follow) std::fprintf(stderr,"trace_idle_s=%.6f\n",stream.idle);
#ifdef BRG_DUET
        if (peer) fclose(peer);
#endif
        costs.close();
        if (fclose(input) || fclose(output)) throw std::runtime_error("cannot flush replay file");
        return 0;
    } catch (const std::exception& e) {
        fprintf(stderr,"%s\n",e.what()); return 1;
    }
}
