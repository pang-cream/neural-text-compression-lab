// Batch interface used by the causal GRU. The entire series of probability
// tables is never materialized. Only one GPU step is staged on the host.
#include "range.hpp"
#include <cstring>

namespace {
struct Codec {
    Mixer mixer;
    int depth, classes;
    Range range;
    Codec(FILE* file, bool encode, int bits, int rows, int mem, int rate, int features)
        : mixer({bits, rows, mem, rate, true, features}), depth(bits), classes(1<<bits), range(file,encode) {}

    // Keep four independent accumulators to avoid a long dependency chain.
    static double sum(const float* p, int n) {
        double a=0, b=0, c=0, d=0;
        int k=0;
        for (; k+3<n; k+=4) {
            a+=p[k]; b+=p[k+1]; c+=p[k+2]; d+=p[k+3];
        }
        for (; k<n; ++k) a+=p[k];
        return (a+b)+(c+d);
    }
    int step(const float* prob, int target) {
        int guess=std::max_element(prob, prob+classes)-prob;
        mixer.begin(guess);
        int off=0;
        for (int h=classes/2; h; h>>=1) {
            double x=sum(prob+off,h), y=sum(prob+off+h,h);
            if (!(x>=0 && y>=0 && x+y<2)) throw std::runtime_error("bad probability table");
            int p=x+y>0 ? int(x*UNIT/(x+y)+.5) : UNIT/2;
            int pred=mixer.predict(std::clamp(p,1,UNIT-1));
            int b=range.code(pred,target>=off+h);
            mixer.observe(b);
            if (b) off+=h;
        }
        return off;
    }
};
}
extern "C" {
void* brg_create(const char* path, int encode, int bits, int rows, int memory, int rate, int features) {
    FILE* file=std::fopen(path,encode?"wb":"rb");
    if (!file) return nullptr;
    try {
        return new Codec(file, encode, bits, rows, memory, rate, features);
    } catch (...) {
        std::fclose(file);
        return nullptr;
    }
}
int brg_batch(void* ptr, const float* tables, int32_t* tokens, int count) {
    auto codec=static_cast<Codec*>(ptr);
    try {
        for (int i=0; i<count; ++i)
            tokens[i]=codec->step(tables+size_t(i)*codec->classes,tokens[i]);
        return 0;
    } catch (...) { return -1; }
}
int brg_finish(void* ptr) {
    std::unique_ptr<Codec> codec(static_cast<Codec*>(ptr));
    int status=0;
    try { codec->range.end(); }
    catch (...) { status=-1; }
    return std::fclose(codec->range.f) ? -1 : status;
}
}
