// Optional adapter linked against an unmodified upstream NNCP build.
// A trace is an ENCODER scratch file. Decoding generates each next probability
// from the live Transformer and never opens a trace.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <sys/types.h>
#if defined(BRG_DUET) || defined(BRG_PIPE)
#include <sys/socket.h>
#endif

extern "C" {
using BOOL = int;
#include "arith.h"
size_t __real_nc_get_param_count(void*);
size_t __wrap_nc_get_param_count(void* parameters) {
    auto n = __real_nc_get_param_count(parameters);
    fprintf(stderr, "online_parameters=%zu\n", n);
    return n;
}
}

#ifdef WITH_MIX
#include "mix.hpp"
#endif

namespace {
[[noreturn]] void fail(const char* reason) {
    fprintf(stderr, "trace codec: %s\n", reason);
    std::exit(1);
}

struct Trace {
    FILE* fp = nullptr;
    FILE* predictions = nullptr;
    int depth = 0;
    uint64_t count = 0, hits = 0;
    bool initialized = false;

    void init(int n, PutBitState* writer) {
        for (int k = n; k > 1; k >>= 1) depth++;
        if ((1 << depth) != n || depth > 15) fail("alphabet must be 2^k, k <= 15");
        // The trace stores the length of the upstream header, the alphabet
        // and exactly one fixed-width record per symbol in arithmetic order.
        if (writer && getenv("BRG_TRACE")) {
            fp = fopen(getenv("BRG_TRACE"), "wb");
            if (!fp) fail("cannot create probability trace");
            uint32_t header[] = {0x31435254, uint32_t(ftell((FILE*)writer->opaque)), uint32_t(n)};
            if (fwrite(header, sizeof(header), 1, fp) != 1) fail("trace header");
        } else if (!writer && getenv("BRG_PREDICTIONS")) {
            predictions = fopen(getenv("BRG_PREDICTIONS"), "wb");
            if (!predictions) fail("cannot create predictions");
        }
        initialized = true;
    }

    ~Trace() {
        if (!initialized) return;
        if ((fp && fclose(fp)) || (predictions && fclose(predictions))) {
            fprintf(stderr, "cannot flush auxiliary stream\n");
            std::_Exit(1);
        }
        fprintf(stderr, "online_hits=%llu online_symbols=%llu\n",
                (unsigned long long)hits, (unsigned long long)count);
    }
};
Trace trace;

int symbol(PutBitState* writer, GetBitState* reader, const float* prob, int n, int target) {
    if (!trace.initialized) trace.init(n, writer);
    // The top prediction is only an evaluation metric. The interval used
    // below never depends on target bits that have not yet been transmitted.
    const uint16_t guess = std::max_element(prob, prob+n) - prob;
#ifdef BRG_PIPE
    // Only the coordinator consumes the entropy stream. This worker has an
    // NNCP model header and exchanges one distribution and one ID per step.
    static const int channel=getenv("BRG_PIPE_FD")?std::atoi(getenv("BRG_PIPE_FD")):-1;
    const ssize_t bytes=ssize_t(n)*sizeof(float);
    uint16_t received=0;
    if (writer || n>8192 || channel<0 || send(channel,prob,bytes,MSG_NOSIGNAL)!=bytes ||
            recv(channel,&received,sizeof(received),MSG_TRUNC)!=sizeof(received) || received>=n)
        fail("incomplete model exchange");
    trace.hits+=received==guess;
    ++trace.count;
    if ((trace.count & 65535)==0)
        fprintf(stderr,"\nonline_progress=%llu hits=%llu\n",
                (unsigned long long)trace.count,(unsigned long long)trace.hits);
    return received;
#endif
#ifdef BRG_DUET
    // The private socket pair exists only between the two local decoder
    // processes. One proposes probabilities, the other consumes the stream.
    // Neither can start its next training update before this symbol is known.
    static const int channel=dense::setting("BRG_PEER_FD",-1);
    static const bool secondary=dense::setting("BRG_SECONDARY",0)!=0;
    if (writer || n>8192 || channel<0) fail("paired decoding needs both model processes");
    const ssize_t bytes=ssize_t(n)*sizeof(float);
    if (secondary) {
        uint16_t received=0;
        if (send(channel,prob,bytes,MSG_NOSIGNAL)!=bytes ||
                recv(channel,&received,sizeof(received),0)!=sizeof(received) || received>=n)
            fail("peer decoder did not return a valid symbol");
        trace.hits+=received==guess;
        ++trace.count;
        return received;
    }
    static std::array<float,8192> second;
    if (recv(channel,second.data(),bytes,MSG_TRUNC)!=bytes) fail("mismatched probability vectors");
#endif
    std::array<uint16_t, 17> entry{};
    entry[1] = guess;
    int lo = 0, size = n;
#ifdef WITH_MIX
    auto& mix = context_mixer(trace.depth);
    mix.begin(guess);
#ifdef BRG_DUET
    mix.peer(std::max_element(second.data(),second.data()+n)-second.data());
#endif
#endif
    for (int k = 0; size > 1; ++k) {
        size >>= 1;
        // Sum both halves independently. This avoids subtractive cancellation
        // for very unlikely symbols after a large left branch.
        double left = 0, right = 0;
        for (int i = 0; i < size; ++i) {
            left += prob[lo+i];
            right += prob[lo+size+i];
        }
        int p = left+right > 0 ? int(left*PROB_UNIT / (left+right) + 0.5) : PROB_UNIT/2;
        p = std::clamp(p, 1, PROB_UNIT-1);
        entry[k+2] = p;
#ifdef WITH_MIX
#ifdef BRG_DUET
        double left2=0,right2=0;
        for(int i=0;i<size;++i) {
            left2+=second[lo+i];
            right2+=second[lo+size+i];
        }
        int q=left2+right2>0?int(left2*PROB_UNIT/(left2+right2)+.5):PROB_UNIT/2;
        p=mix.predict_pair(p,std::clamp(q,1,PROB_UNIT-1));
#else
        p = mix.predict(p);
#endif
#endif
        int bit;
        if (writer) {
            bit = target >= lo+size;
            put_bit(writer, p, bit);
        } else {
            bit = get_bit(reader, p);
        }
#ifdef WITH_MIX
        mix.observe(bit);
#endif
        if (bit) lo += size;
    }
    entry[0] = lo;
#ifdef BRG_DUET
    if (send(channel,entry.data(),sizeof(uint16_t),MSG_NOSIGNAL)!=sizeof(uint16_t))
        fail("cannot send the recovered symbol to the second model");
#endif
    if (trace.fp && fwrite(entry.data(), sizeof(uint16_t), trace.depth+2, trace.fp)
                    != size_t(trace.depth+2)) fail("cannot write trace");
    if (trace.predictions && fwrite(&guess, sizeof(guess), 1, trace.predictions) != 1)
        fail("cannot write predictions");
    trace.hits += lo == guess;
    ++trace.count;
    if ((trace.count & 65535) == 0)
        fprintf(stderr, "\nonline_progress=%llu hits=%llu\n",
                (unsigned long long)trace.count, (unsigned long long)trace.hits);
    return lo;
}
}
extern "C" void __wrap_write_sym(PutBitState* pb, const float* p, int n, int target) {
    symbol(pb, nullptr, p, n, target);
}
extern "C" int __wrap_read_sym(GetBitState* gb, const float* p, int n) {
    return symbol(nullptr, gb, p, n, 0);
}
