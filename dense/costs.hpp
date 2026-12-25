// Optional encoder-only accounting. Float32 surprisal by symbol never enters
// the arithmetic stream. The actual file lengths remain the storage metric.
#pragma once
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>

struct BitCosts {
    FILE* out=nullptr;
    double sum=0;
    explicit BitCosts(bool encode) {
        if (encode && std::getenv("BRG_COST_PATH")) {
            out=std::fopen(std::getenv("BRG_COST_PATH"),"wb");
            if (!out) throw std::runtime_error("cannot create cost diagnostics");
        }
    }
    void add(int probability) {
        if (out) sum+=15.-std::log2(double(probability));
    }
    void symbol() {
        if (!out) return;
        const float value=float(sum);
        if (std::fwrite(&value, sizeof(value), 1, out)!=1)
            throw std::runtime_error("cannot write cost diagnostics");
        sum=0;
    }
    void close() {
        if (out && std::fclose(out))
            throw std::runtime_error("cannot flush cost diagnostics");
        out=nullptr;
    }
};
