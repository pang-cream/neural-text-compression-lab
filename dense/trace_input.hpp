#pragma once
#include <chrono>
#include <thread>
#include <cstdio>
#include <cstdint>
#include <stdexcept>

// An optional encoder pipeline can consume append-only trace records as the
// GPU produces them. A stdio buffer flush may split a record at any byte.
// Count only time spent waiting for input, not time spent in the mixer.
struct Input {
    bool follow=false;
    double idle=0;
    void read(FILE* file,void* data,size_t length) {
        auto* dest=static_cast<uint8_t*>(data);
        size_t n=std::fread(dest,1,length,file);
        if (n==length) return;
        if (!follow || std::ferror(file)) throw std::runtime_error("truncated trace");
        using clock=std::chrono::steady_clock;
        auto start=clock::now();
        while (n<length) {
            if (std::ferror(file) || clock::now()-start>std::chrono::minutes(15))
                throw std::runtime_error("trace stream did not complete");
            std::this_thread::sleep_for(std::chrono::milliseconds(250));
            std::clearerr(file);
            n+=std::fread(dest+n,1,length-n,file);
        }
        idle+=std::chrono::duration<double>(clock::now()-start).count();
    }
};
