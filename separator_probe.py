"""Measure reversible collapsing of whitespace and punctuation runs."""
import argparse
from collections import Counter
from hashlib import sha256
from itertools import chain
import json
from pathlib import Path
import re
import struct
import sys
from unicodedata import category

import numpy as np
import zstandard as zstd

from codec import header_bytes
from corpus import tokenize

LENGTH = struct.Struct("<I")


def separator_pattern():
    punctuation = "".join(chr(cp) for cp in range(sys.maxunicode + 1)
                          if category(chr(cp)).startswith("P"))
    return re.compile(r"[\s" + re.escape(punctuation) + "]+")


def marker_for(text):
    candidates = chain(("\x1e", "\x1f"), map(chr, range(0xE000, 0xF900)))
    for marker in candidates:
        if marker not in text:
            return marker
    raise ValueError("No unused placeholder character was found")


def separator_mask(text):
    chars = np.frombuffer(text.encode("utf-32-le", "surrogatepass"), dtype="<u4")
    limit = int(chars.max(initial=0)) + 1
    flags = np.fromiter((chr(cp).isspace() or category(chr(cp)).startswith("P")
                         for cp in range(limit)), dtype=bool, count=limit)
    separator = flags[chars]
    continuation = np.zeros_like(separator)
    continuation[1:] = separator[1:] & separator[:-1]
    return chars, separator, continuation


def split_codepoints(manifest, raw, level):
    """Flag the first character of each separator run, using a tiny separator alphabet."""
    text = raw.decode("utf-8", "surrogateescape")
    marker = ord(marker_for(text))
    chars, separator, continuation = separator_mask(text)
    dictionary, ids = np.unique(chars[separator], return_inverse=True)
    if len(dictionary) > 32768:
        raise ValueError("Too many distinct separator codepoints")
    codes = (ids.astype("<u2") << 1) | continuation[separator]
    normalized = chars.copy()
    normalized[separator] = marker
    normalized = normalized[~continuation].tobytes().decode("utf-32-le", "surrogatepass")
    data = normalized.encode("utf-8", "surrogateescape")
    packer = zstd.ZstdCompressor(level=level, write_checksum=True)
    meta = dict(manifest, marker=marker, separator_format="continuation-bit",
                normalized_sha256=sha256(data).hexdigest())
    return meta, data, packer.compress(dictionary), packer.compress(codes)


def expand_codepoints(normalized, marker, dictionary, packed):
    """Recover the exact separator sequence by scattering into its expanded offsets."""
    words = np.frombuffer(dictionary, dtype="<u4")
    codes = np.frombuffer(packed, dtype="<u2")
    mask = normalized == marker
    if not codes.size:
        if mask.any():
            raise ValueError("Missing separator codes")
        return normalized
    starts = (codes & 1) == 0
    positions = np.flatnonzero(mask)
    if not starts[0] or starts.sum() != positions.size or int(codes.max()) >> 1 >= words.size:
        raise ValueError("Invalid separator run")
    index = np.cumsum(starts, dtype=np.int64) - 1
    offsets = positions[index] + np.arange(codes.size) - index
    restored = np.empty(normalized.size + codes.size - positions.size, dtype="<u4")
    body = np.ones(restored.size, dtype=bool)
    body[offsets] = False
    restored[offsets] = words[codes >> 1]
    restored[body] = normalized[~mask]
    return restored


def pack_dictionary(words):
    pieces = []
    for word in words:
        data = word.encode("utf-8", "surrogateescape")
        pieces.extend((LENGTH.pack(len(data)), data))
    return b"".join(pieces)


def unpack_dictionary(data):
    words = []
    offset = 0
    while offset < len(data):
        length, = LENGTH.unpack_from(data, offset)
        offset += LENGTH.size
        end = offset + length
        if end > len(data):
            raise ValueError("Separator dictionary is truncated")
        words.append(data[offset:end].decode("utf-8", "surrogateescape"))
        offset = end
    return words


def restore(main, dictionary, ids, dtype, marker):
    unpacker = zstd.ZstdDecompressor()
    normalized = unpacker.decompress(main).decode("utf-8", "surrogateescape")
    words = unpack_dictionary(unpacker.decompress(dictionary))
    runs = np.frombuffer(unpacker.decompress(ids), dtype=dtype)
    return splice_runs(normalized, words, runs, marker)


def splice_runs(normalized, words, runs, marker):
    segments = normalized.split(marker)
    if runs.size != len(segments) - 1 or (runs.size and runs.max() >= len(words)):
        raise ValueError("Separator stream does not match the placeholders")
    pieces = chain.from_iterable(zip(segments[:-1], (words[i] for i in runs), strict=True))
    return "".join(chain(pieces, (segments[-1],))).encode("utf-8", "surrogateescape")


def probe(source, level):
    manifest, raw = tokenize(source)
    text = raw.decode("utf-8", "surrogateescape")
    if not text:
        raise ValueError("The probe requires a nonempty corpus")
    pattern = separator_pattern()
    marker = marker_for(text)
    separators = pattern.findall(text)
    normalized = pattern.sub(marker, text)
    counts = Counter(separators)
    words = sorted(counts, key=lambda value: (-counts[value], value))
    mapping = {word: idx for idx, word in enumerate(words)}
    dtype = np.dtype("u1" if len(words) <= 2**8 else "<u2" if len(words) <= 2**16 else "<u4")
    ids = np.fromiter((mapping[word] for word in separators), dtype=dtype, count=len(separators))
    cut = sum(len(word) * count for word, count in counts.items())
    del separators

    packer = zstd.ZstdCompressor(level=level, write_checksum=True)
    main = packer.compress(normalized.encode("utf-8", "surrogateescape"))
    dictionary = packer.compress(pack_dictionary(words))
    runs = packer.compress(ids)
    recovered = restore(main, dictionary, runs, dtype, marker)
    if recovered != raw or sha256(recovered).hexdigest() != manifest["sha256"]:
        raise ValueError("Separator normalization changed the source bytes")

    base_payload = packer.compress(raw)
    base_meta = header_bytes(dict(manifest, mode="zstd", weight_bytes=0))
    segments = dict(main_bytes=len(main), dictionary_bytes=len(dictionary), run_ids_bytes=len(runs))
    normalized_meta = header_bytes(dict(manifest, mode="separator-zstd", weight_bytes=0,
                                        marker=ord(marker), id_dtype=dtype.str, **segments))
    samples = []
    for offset in np.linspace(0, max(0, len(text) - 120), 6, dtype=np.int64):
        original = text[offset:offset + 120]
        samples.append(dict(char_offset=int(offset), original=original,
                            normalized_display=pattern.sub("〈SEP〉", original)))
    return dict(source_bytes=len(raw), files=len(manifest["files"]), source_sha256=manifest["sha256"],
                verified=True, source_tokens=len(text), normalized_tokens=len(normalized),
                content_tokens=len(text) - cut, separator_tokens=cut, placeholder_count=ids.size,
                unique_runs=len(words), multi_char_runs=sum(n for word, n in counts.items() if len(word) > 1),
                mixed_space_newline_runs=sum(n for word, n in counts.items() if " " in word and "\n" in word),
                token_reduction=1 - len(normalized) / len(text), placeholder_share=ids.size / len(normalized),
                marker=f"U+{ord(marker):04X}", level=level,
                zstd_baseline_bytes=len(base_meta) + len(base_payload),
                normalized_header_bytes=len(normalized_meta), **segments,
                normalized_total_bytes=len(normalized_meta) + sum(segments.values()),
                common_runs=[dict(text=repr(word), count=n) for word, n in counts.most_common(8)],
                samples=samples)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--level", type=int, default=3)
    args = parser.parse_args()
    if args.output.resolve().is_relative_to(args.source.resolve()):
        parser.error("write the report outside the input corpus")
    report = probe(args.source, args.level)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=True, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "samples"}, ensure_ascii=False))


if __name__ == "__main__":
    main()
