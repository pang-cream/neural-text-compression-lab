"""Attribute main-stream model bits by source character group.

These conditional lengths explain the measured file. They are not an
information-theoretic lower bound. All costs are encoder-only diagnostics.
"""
import lzma
import struct

import numpy as np

from dense.ordering import arrange
from dense.tokens import undo_lanes

CATEGORIES = ("han", "marker", "ascii_digits", "ascii_letters", "other", "mixed_phrase")
LABELS = ("汉字", "占位符", "ASCII 数字", "ASCII 字母", "其他", "混合词组")


def classify(raw, marker):
    codes = np.frombuffer(raw.decode("utf-8", "surrogateescape").encode("utf-32-le", "surrogatepass"),
                          dtype="<u4")
    lookup = np.full(max(0x32400, int(codes.max())+1, marker+1), 4, dtype="u1")
    for lo, hi in ((0x3400,0x4dbf), (0x4e00,0x9fff), (0xf900,0xfaff),
                   (0x20000,0x2fa1f), (0x30000,0x323af)):
        lookup[lo:hi+1] = 0
    lookup[48:58] = 2
    lookup[65:91] = lookup[97:123] = 3
    lookup[marker] = 1
    return lookup[codes]


def word_lengths(seq, rules):
    data = lzma.decompress(rules)
    alphabet, count = struct.unpack_from("<HH", data)
    merged = np.frombuffer(data, "<u2", count=count*2, offset=4).reshape(-1,2)
    order = np.frombuffer(data, "<u2", offset=4+4*count)
    lengths = np.ones(alphabet+count, dtype=np.int32)
    for i,(a,b) in enumerate(merged,alphabet):
        lengths[i] = lengths[a]+lengths[b]
    return lengths[order][seq]


def summarize(path, raw, marker, seq, index, reverse, payload_size, *,
              direct=None, interleaved=0, phrases=None):
    tags = arrange(classify(raw, marker), index)
    count = len(tags)
    if reverse:
        tags = tags[::-1]
    costs = np.fromfile(path, dtype="<f4")
    symbol_count = len(costs)
    if interleaved:
        costs = undo_lanes(costs, interleaved)
    if not np.isfinite(costs).all() or np.any(costs<0):
        raise ValueError("Invalid arithmetic diagnostics")
    if direct and len(costs) != len(seq):
        # A rare character consumes two arithmetic symbols.
        escaped = seq >= direct
        if len(costs) != len(seq) + int(escaped.sum()):
            raise ValueError("Wrong number of escaped symbols")
        positions = np.arange(len(seq), dtype=np.int32)
        positions += np.cumsum(escaped, dtype=np.int32)
        positions -= escaped
        costs = np.add.reduceat(costs, positions)
        del positions
    lengths = None
    if phrases is not None:
        lengths = word_lengths(seq, phrases)
        if int(lengths.sum()) != count:
            raise ValueError("Unexpected phrase lengths")
        starts = np.cumsum(lengths, dtype=np.int32)-lengths
        low = np.minimum.reduceat(tags, starts)
        high = np.maximum.reduceat(tags, starts)
        tags = np.where(low == high, low, 5)
    if len(costs) != len(tags) or len(tags) != len(seq):
        raise ValueError("Mismatched character groups")
    counts = np.bincount(tags, weights=lengths, minlength=len(CATEGORIES))
    bits = np.bincount(tags, weights=costs, minlength=len(CATEGORIES))
    assert int(counts.sum()) == count
    rows = {CATEGORIES[i]: dict(chars=int(n), model_bits=float(b), bits_per_char=float(b/n))
            for i,(n,b) in enumerate(zip(counts,bits,strict=True)) if n}
    return dict(groups=rows, model_bits=float(bits.sum()), symbols=symbol_count, characters=count,
                stream_bytes=payload_size, coding_delta_bits=float(payload_size*8 - bits.sum()))
