// Reconstruct normalized UTF-8 and original UTF-8 in parallel. Keep both digests.
#include <algorithm>
#include <cstdint>
#include <vector>

namespace {
constexpr size_t chunk = 1u << 17;
struct Word {
    uint8_t bytes[4];
    uint8_t size;

    explicit Word(uint32_t c) : bytes{}, size(0) {
        if (c <= 0x7f || (c >= 0xdc80 && c <= 0xdcff)) {
            // Match Python's UTF-8 surrogateescape for undecodable bytes.
            bytes[0] = uint8_t(c);
            size = 1;
        } else if (c < 0x800) {
            bytes[0] = 0xc0 | (c >> 6);
            size = 2;
        } else if (c <= 0xffff && (c < 0xd800 || c > 0xdfff)) {
            bytes[0] = 0xe0 | (c >> 12);
            size = 3;
        } else if (c >= 0x10000 && c <= 0x10ffff) {
            bytes[0] = 0xf0 | (c >> 18);
            size = 4;
        }
        for (unsigned i = 1; i < size; ++i) {
            bytes[i] = 0x80 | ((c >> (6 * (size - 1 - i))) & 63);
        }
    }
    void emit(uint8_t *&out) const {
        *out++ = bytes[0];
        if (size >= 2) *out++ = bytes[1];
        if (size >= 3) *out++ = bytes[2];
        if (size >= 4) *out++ = bytes[3];
    }
};
struct Offsets {
    size_t normal = 0;
    size_t raw = 0;
    size_t separators = 0;
};
}  // namespace

extern "C" int64_t restore_utf8(const uint16_t *tokens, size_t count, const uint32_t *vocab,
                                size_t symbols, int marker, const uint32_t *dictionary,
                                size_t words, const uint16_t *codes, size_t length,
                                uint8_t *normal, uint8_t *raw, size_t expected, int threads) {
    if (threads < 1 || !count || !symbols || symbols > 65535 || words > 32768) return -1;
    try {
        std::vector<Word> text, punctuation;
        for (size_t i = 0; i < symbols; ++i) {
            text.emplace_back(vocab[i]);
            if (!text.back().size) return -1;
        }
        for (size_t i = 0; i < words; ++i) {
            punctuation.emplace_back(dictionary[i]);
            if (!punctuation.back().size) return -1;
        }
        const size_t blocks = (count + chunk - 1) / chunk;
        std::vector<Offsets> offsets(blocks);
        int failed = 0;
        #pragma omp parallel for num_threads(threads) schedule(static) reduction(|:failed)
        for (size_t i = 0; i < blocks; ++i) {
            size_t bytes = 0, body = 0, marks = 0;
            for (size_t j = i * chunk; j < std::min(count, (i + 1) * chunk); ++j) {
                const auto id = tokens[j];
                if (id >= symbols) {
                    failed = 1;
                    break;
                }
                const auto size = text[id].size;
                bytes += size;
                body += id == marker ? 0 : size;
                marks += id == marker;
            }
            offsets[i] = {bytes, body, marks};
        }
        if (failed) return -1;
        Offsets total;
        // Only a separator run's first code has bit zero clear.
        for (auto &item : offsets) {
            const auto saved = item;
            item = total;
            total.normal += saved.normal;
            total.raw += saved.raw;
            for (size_t i = 0; i < saved.separators; ++i) {
                if (total.separators >= length || (codes[total.separators] & 1)) return -1;
                do {
                    const unsigned id = codes[total.separators++] >> 1;
                    if (id >= words) return -1;
                    total.raw += punctuation[id].size;
                } while (total.separators < length && (codes[total.separators] & 1));
            }
        }
        if (total.raw != expected || total.separators != length) return -1;
        #pragma omp parallel for num_threads(threads) schedule(static)
        for (size_t i = 0; i < blocks; ++i) {
            auto *normalized = normal + offsets[i].normal;
            auto *expanded = raw + offsets[i].raw;
            size_t cursor = offsets[i].separators;
            for (size_t j = i * chunk; j < std::min(count, (i + 1) * chunk); ++j) {
                const auto id = tokens[j];
                text[id].emit(normalized);
                if (id == marker) {
                    do {
                        punctuation[codes[cursor++] >> 1].emit(expanded);
                    } while (cursor < length && (codes[cursor] & 1));
                } else {
                    text[id].emit(expanded);
                }
            }
        }
        return int64_t(total.normal);
    } catch (...) {
        return -1;
    }
}
