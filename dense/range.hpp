#pragma once
#include "mix.hpp"

namespace {
using namespace dense;
struct Range {
    FILE *f;
    bool writing;
    uint32_t low=0, high=UINT32_MAX, x=0;
    uint8_t read() {
        int c = std::getc(f);
        if (c<0) throw std::runtime_error("truncated arithmetic stream");
        return uint8_t(c);
    }
    Range(FILE* file, bool enc):f(file), writing(enc) {
        if (!writing)
            for (int i=0; i<4; ++i) x=(x<<8)|read();
    }
    int code(int p0, int bit) {
        uint32_t mid = low + (uint64_t(high-low)*p0 >> 15);
        if (!writing) bit = x>mid;
        if (bit) low=mid+1;
        else high=mid;
        while ((low ^ high)<0x1000000u) {
            if (writing) std::putc(low>>24,f);
            else x=(x<<8)|read();
            high=(high<<8)|255;
            low<<=8;
        }
        return bit;
    }
    void end() {
        if (writing) {
            for (int i=0; i<4; ++i) {
                std::putc(low>>24,f);
                low<<=8;
            }
        } else if (std::getc(f)!=EOF) throw std::runtime_error("trailing arithmetic bytes");
    }
};
}
