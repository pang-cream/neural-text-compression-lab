// One independent rANS state per causal sequence. All symbols have a nonzero
// frequency. Integer sums and the same half-precision logits define both CDFs.
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cub/block/block_reduce.cuh>
#include <cub/block/block_scan.cuh>
#include <cstdint>

namespace {
constexpr int bits = 20;
constexpr uint32_t scale = 1u << bits;
constexpr uint32_t lower = 1u << 23;
constexpr int threads = 256;
struct Maximum {
    __device__ float operator()(float a, float b) const { return fmaxf(a, b); }
};

// Reconstruct a short local match index from the decoded prefix only. Lane k
// records the most recent continuation of a suffix of length 1,2,3,4,5,6,8,12.
// Hash collisions may evict a match but cannot introduce a spurious one.
__device__ int prefix_match(const int32_t* tokens, int16_t* history, int row, int batch, int step) {
    const int lane = threadIdx.x;
    const int length = lane == 7 ? 12 : (lane == 6 ? 8 : lane + 1);
    int match = -1;
    if (lane < 8 && length <= step) {
        uint32_t hash = uint32_t(tokens[(step - 1) * batch + row]);
        for (int i = 2; i <= length; ++i)
            hash = (hash * 0x9e3779b1u) ^ uint32_t(tokens[(step - i) * batch + row]);
        const int bucket = (hash ^ (hash >> 16)) & 2047;
        int16_t* slot = history + ((size_t(row) * 2048 + bucket) * 8 + lane);
        int previous = int(*slot);
        *slot = int16_t(step);
        if (previous >= length && previous < step) {
            bool same = true;
            for (int i = 1; i <= length; ++i)
                same &= tokens[(step - i) * batch + row] == tokens[(previous - i) * batch + row];
            if (same) match = (lane << 16) | tokens[previous * batch + row];
        }
    }
    const uint32_t active = __ballot_sync(0xffffffff, match >= 0);
    return __shfl_sync(0xffffffff, match, active ? 31 - __clz(active) : 0);
}

template<int classes>
__global__ void code_step(const half* logits, int32_t* tokens, uint2* intervals,
                          const uint8_t* bytes, const int32_t* endpoints, uint2* states,
                          int32_t* failed, int16_t* history, const int32_t* odds,
                          int batch, int n, int block, int step) {
    const int row = blockIdx.x;
    if (row * block + step >= n) return;
    const int col = threadIdx.x;
    const int index = step * batch + row;
    const int per = classes / threads;
    const int begin = col * per;
    using Reduce = cub::BlockReduce<float, threads>;
    using Scan = cub::BlockScan<uint32_t, threads>;
    __shared__ union {
        typename Reduce::TempStorage reduce;
        typename Scan::TempStorage scan;
    } storage;
    __shared__ float maximum;
    __shared__ int copied;
    if (history && col < 32) {
        const int choice = prefix_match(tokens, history, row, batch, step);
        if (!col) copied = choice;
    }
    float values[per];
    uint32_t freqs[per];
    float high = -65504.f;
    #pragma unroll
    for (int j = 0; j < per; ++j) {
        values[j] = __half2float(logits[row * classes + begin + j]);
        high = fmaxf(high, values[j]);
    }
    const float top = Reduce(storage.reduce).Reduce(high, Maximum{});
    if (!col) maximum = top;
    __syncthreads();
    // Sum is bounded by 2048 * 2**20. Fixed-point masses prevent reduction
    // order from affecting the CDF. Round cumulative boundaries only once.
    uint32_t partial = 0;
    #pragma unroll
    for (int j = 0; j < per; ++j) {
        freqs[j] = __float2uint_rn(expf(values[j] - maximum) * 1048576.f);
        partial += freqs[j];
    }
    uint32_t base, mass;
    Scan(storage.scan).ExclusiveSum(partial, base, mass);
    if (mass == 0 || !isfinite(maximum)) {
        if (!col) atomicExch(failed, 1);
        return;
    }
    const int end = intervals ? 0 : endpoints[row + 1];
    uint32_t state = 0;
    int cursor = 0;
    if (!intervals) {
        if (!step) {
            cursor = endpoints[row];
            // Lengths have been validated on the host.
            #pragma unroll
            for (int i = 0; i < 4; ++i) state |= uint32_t(bytes[cursor++]) << (8 * i);
        } else {
            auto item = states[row];
            state = item.x;
            cursor = int(item.y);
        }
        if (state < lower || state >= lower * 256u || cursor > end) {
            if (!col) atomicExch(failed, 1);
            return;
        }
    }
    const uint32_t slot = state & (scale - 1);
    const int choice = history ? copied : -1;
    const int candidate = choice & 65535;
    const uint64_t extra = choice < 0 ? 0 : (uint64_t(mass) * odds[choice >> 16] + 512) >> 10;
    const uint64_t sum = uint64_t(mass) + extra;
    const uint64_t target = uint64_t(slot + 1) * sum;
    const uint32_t remaining = scale - classes;
    uint64_t left = (uint64_t(base) + (candidate < begin ? extra : 0)) * remaining + uint64_t(begin) * sum;
    // Only one thread needs to do the two integer divisions.
    const int symbol = intervals ? tokens[index] : -1;
    const uint64_t inside = candidate >= begin && candidate < begin + per ? extra : 0;
    const uint64_t right = left + (uint64_t(partial) + inside) * remaining + uint64_t(per) * sum;
    if (intervals ? (symbol < begin || symbol >= begin + per) : (target <= left || target > right))
        return;
    #pragma unroll
    for (int j = 0; j < per; ++j) {
        const uint64_t more = begin + j == candidate ? extra : 0;
        const uint64_t next = left + (uint64_t(freqs[j]) + more) * remaining + sum;
        if (intervals ? symbol == begin + j : target <= next) {
            const uint32_t start = uint32_t(left / sum);
            const uint32_t freq = uint32_t(next / sum) - start;
            if (intervals) {
                intervals[index] = make_uint2(start, freq);
            } else {
                state = freq * (state >> bits) + (slot - start);
                while (state < lower) {
                    if (cursor >= end) {
                        atomicExch(failed, 1);
                        return;
                    }
                    state = (state << 8) | bytes[cursor++];
                }
                tokens[index] = begin + j;
                states[row] = make_uint2(state, cursor);
                if ((step + 1 == block || row * block + step + 1 == n)
                    && (state != lower || cursor != end)) atomicExch(failed, 1);
            }
            return;
        }
        left = next;
    }
    atomicExch(failed, 1);
}

__global__ void pack_blocks(const uint2* intervals, uint8_t* packed, int32_t* lengths,
                            int batch, int n, int block) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= batch || row * block >= n) return;
    const int cap = 3 * block + 4;
    uint8_t* stop = packed + (row + 1) * cap;
    uint8_t* out = stop;
    uint32_t state = lower;
    for (int t = min(block, n - row * block) - 1; t >= 0; --t) {
        const uint2 pair = intervals[t * batch + row];
        if (pair.y == 0 || pair.y > scale || pair.x >= scale || pair.x + pair.y > scale) {
            lengths[row] = -1;
            return;
        }
        const uint32_t limit = ((lower >> bits) << 8) * pair.y;
        while (state >= limit) {
            *--out = uint8_t(state);
            state >>= 8;
        }
        state = ((state / pair.y) << bits) + (state % pair.y) + pair.x;
    }
    for (int i = 24; i >= 0; i -= 8) *--out = uint8_t(state >> i);
    lengths[row] = int(stop - out);
}
} // namespace

extern "C" int stream_step(const half* logits, int32_t* tokens, uint2* intervals, const uint8_t* bytes,
                           const int32_t* endpoints, uint2* states, int32_t* failed,
                           int16_t* history, const int32_t* odds, int batch, int n,
                           int block, int step, int classes, cudaStream_t stream) {
    #define LAUNCH(c) code_step<c><<<batch,threads,0,stream>>>(logits, tokens, intervals, bytes, \
        endpoints, states, failed, history, odds, batch, n, block, step)
    switch (classes) {
        case 256: LAUNCH(256); break;
        case 512: LAUNCH(512); break;
        case 1024: LAUNCH(1024); break;
        case 2048: LAUNCH(2048); break;
        default: return -1;
    }
    #undef LAUNCH
    return cudaGetLastError();
}

extern "C" int stream_pack(const uint2* intervals, uint8_t* bytes, int32_t* lengths, int batch,
                           int n, int block, cudaStream_t stream) {
    pack_blocks<<<(batch + 127) / 128,128,0,stream>>>(intervals, bytes, lengths, batch, n, block);
    return cudaGetLastError();
}
