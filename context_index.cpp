// Rebuild the first occurrence of each context directly from its visible neighbors.
// The hash only partitions work. Equality always includes all selected token IDs.
#include <algorithm>
#include <array>
#include <cstdint>
#include <limits>
#include <new>
#include <vector>

namespace {
constexpr int offsets[] = {0, 1, -1, 2, -2, 3, -3, 4};
constexpr unsigned partitions = 2048;
constexpr uint32_t empty = std::numeric_limits<uint32_t>::max();
using Histogram = std::array<size_t, partitions>;

struct Context {
    const uint16_t* anchors;
    size_t size;
    int width;

    uint16_t value(uint32_t pos, int slot) const {
        const int64_t neighbor = int64_t(pos) + offsets[slot];
        if (neighbor < 0 || size_t(neighbor) >= size || (neighbor >> 5) != (pos >> 5)) {
            return 65535;
        }
        return anchors[neighbor];
    }

    uint32_t hash(uint32_t pos) const {
        uint32_t result = 2166136261u;
        for (int i = 0; i < width; ++i) {
            result = (result ^ value(pos, i)) * 16777619u;
        }
        result ^= result >> 16;
        result *= 0x7feb352du;
        result ^= result >> 15;
        return result;
    }

    bool equal(uint32_t left, uint32_t right) const {
        for (int i = 0; i < width; ++i) {
            if (value(left, i) != value(right, i)) return false;
        }
        return true;
    }
};
}  // namespace

extern "C" int first_occurrences(const uint16_t* anchors, size_t visible, size_t count,
                                 int width, int threads, uint32_t* leaders) {
    if (count > visible || count >= empty || width < 1 || width > 8 || threads < 1) return 1;
    try {
        const Context keys{anchors, visible, width};
        std::vector<Histogram> histograms(threads, Histogram{});
        std::vector<uint32_t> hashes(count);
        std::vector<uint32_t> order(count);
        #pragma omp parallel for num_threads(threads) schedule(static)
        for (int chunk = 0; chunk < threads; ++chunk) {
            for (size_t i = count * chunk / threads; i < count * (chunk + 1) / threads; ++i) {
                hashes[i] = keys.hash(i);
                ++histograms[chunk][hashes[i] % partitions];
            }
        }
        size_t cursor = 0;
        std::array<size_t, partitions + 1> boundaries{};
        for (unsigned p = 0; p < partitions; ++p) {
            boundaries[p] = cursor;
            for (auto& offsets_for_chunk : histograms) {
                const size_t length = offsets_for_chunk[p];
                offsets_for_chunk[p] = cursor;
                cursor += length;
            }
        }
        boundaries[partitions] = cursor;
        // Each partition visits inputs in corpus order regardless of thread count.
        #pragma omp parallel for num_threads(threads) schedule(static)
        for (int chunk = 0; chunk < threads; ++chunk) {
            for (size_t i = count * chunk / threads; i < count * (chunk + 1) / threads; ++i) {
                order[histograms[chunk][hashes[i] % partitions]++] = i;
            }
        }
        int failed = 0;
        #pragma omp parallel for num_threads(threads) schedule(dynamic, 4) reduction(|:failed)
        for (unsigned p = 0; p < partitions; ++p) {
            const size_t begin = boundaries[p], end = boundaries[p + 1];
            size_t capacity = 1;
            while (capacity < (end - begin) * 2) capacity *= 2;
            try {
                std::vector<uint32_t> table(capacity, empty);
                for (size_t j = begin; j < end; ++j) {
                    const uint32_t pos = order[j];
                    size_t slot = (hashes[pos] / partitions) & (capacity - 1);
                    while (table[slot] != empty && !keys.equal(pos, table[slot])) {
                        slot = (slot + 1) & (capacity - 1);
                    }
                    if (table[slot] == empty) table[slot] = pos;
                    leaders[pos] = table[slot];
                }
            } catch (const std::bad_alloc&) {
                failed = 1;
            }
        }
        return failed ? 2 : 0;
    } catch (const std::bad_alloc&) {
        return 2;
    }
}
