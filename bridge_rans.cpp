// Independent rANS blocks over the quotient distributions of a frozen network.
// Frequencies are strictly positive and sum to 2^15. The last CDF entry is implicit.
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <vector>

namespace {
constexpr unsigned bits = 15;
constexpr uint32_t total = 1u << bits;
constexpr uint32_t lower = 1u << 23;

int encode_block(const uint16_t *cdf, int columns, const uint16_t *values,
                 int begin, int end, uint8_t *out, int capacity) {
    uint32_t state = lower;
    uint8_t *cursor = out + capacity;
    for (int i = end - 1; i >= begin; --i) {
        const auto *row = cdf + size_t(i) * columns;
        const auto symbol = values[i];
        if (symbol > columns) return -1;
        const uint32_t lo = symbol ? row[symbol - 1] : 0;
        const uint32_t hi = symbol == columns ? total : row[symbol];
        if (hi <= lo || hi > total) return -1;
        const uint32_t freq = hi - lo;
        const uint32_t limit = ((lower >> bits) << 8) * freq;
        while (state >= limit) {
            *--cursor = uint8_t(state);
            state >>= 8;
        }
        state = ((state / freq) << bits) + (state % freq) + lo;
    }
    for (int shift = 24; shift >= 0; shift -= 8) *--cursor = uint8_t(state >> shift);
    return int(out + capacity - cursor);
}

bool decode_block(const uint16_t *cdf, int columns, uint16_t *values,
                  int begin, int end, const uint8_t *data, const uint8_t *stop) {
    uint32_t state = 0;
    for (int shift = 0; shift < 32; shift += 8) state |= uint32_t(*data++) << shift;
    if (state < lower || state >= (lower << 8)) return false;
    for (int i = begin; i < end; ++i) {
        const auto *row = cdf + size_t(i) * columns;
        const uint32_t residue = state & (total - 1);
        // Character IDs are frequency ordered. Most quotients are 0 or 1.
        int symbol = 0;
        while (symbol < columns && row[symbol] <= residue) ++symbol;
        const uint32_t lo = symbol ? row[symbol - 1] : 0;
        const uint32_t hi = symbol == columns ? total : row[symbol];
        if (hi <= lo || hi > total) return false;
        values[i] = uint16_t(symbol);
        state = (hi - lo) * (state >> bits) + (residue - lo);
        while (state < lower) {
            if (data == stop) return false;
            state = (state << 8) | *data++;
        }
    }
    return data == stop && state == lower;
}
}  // namespace

template<int block, int length_bytes>
static int code_stream(const uint16_t *cdf, int rows, int columns, uint16_t *values,
                       uint8_t *packed, size_t available, int threads, int encode) {
    constexpr int capacity = 2 * block + 4;
    if (rows <= 0 || rows > (1 << 26) || columns < 1 || columns > 511 || threads < 1)
        return -1;
    try {
        const int count = (rows + block - 1) / block;
        if (encode && available < size_t(count) * (capacity + length_bytes)) return -1;
        std::vector<int> sizes(count), offsets(count);
        size_t used = 0;
        if (!encode) {
            for (int j = 0; j < count; ++j) {
                if (used + length_bytes > available) return -1;
                uint32_t length=0;
                for (int k=0;k<length_bytes;++k) length|=uint32_t(packed[used++])<<(8*k);
                if (length < 4 || length > capacity || used + length > available)
                    return -1;
                sizes[j]=length;
                offsets[j] = int(used);
                used += sizes[j];
            }
        }
        int failed = 0;
        #pragma omp parallel for schedule(static) num_threads(std::min(threads, count)) reduction(|:failed)
        for (int j = 0; j < count; ++j) {
            const int begin = j * block;
            const int end = std::min(rows, begin + block);
            if (encode) {
                auto *out = packed + j * (capacity + length_bytes) + length_bytes;
                sizes[j] = encode_block(cdf, columns, values, begin, end, out, capacity);
                if (sizes[j] < 0) failed = 1;
            } else {
                const auto *input = packed + offsets[j];
                if (!decode_block(cdf, columns, values, begin, end, input, input + sizes[j]))
                    failed = 1;
            }
        }
        if (failed) return -1;
        if (encode) {
            for (int j = 0; j < count; ++j) {
                const int length = sizes[j];
                for (int k=0;k<length_bytes;++k) packed[used++] = uint8_t(length>>(8*k));
                std::memmove(packed + used, packed + (j + 1) * (capacity + length_bytes) - length, length);
                used += length;
            }
        }
        return int(used);
    } catch (...) {
        return -1;
    }
}

extern "C" int quotient_rans(const uint16_t *cdf, int rows, int columns, uint16_t *values,
                             uint8_t *packed, size_t available, int threads, int encode) {
    return code_stream<2048,2>(cdf,rows,columns,values,packed,available,threads,encode);
}

extern "C" int quotient_wide(const uint16_t *cdf, int rows, int columns, uint16_t *values,
                            uint8_t *packed, size_t available, int threads, int encode) {
    return code_stream<262144,4>(cdf,rows,columns,values,packed,available,threads,encode);
}
