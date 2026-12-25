"""Prepare reversible separator normalization and compare matched body characters."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import time

import numpy as np
import torch
import zstandard as zstd

from codec import HEADER, restore
from context_codec import build_model, infer, split_tokens
from context_model import corpus_tokens
from corpus import tokenize
from model import DTYPES
from separator_probe import marker_for, pack_dictionary, separator_pattern, splice_runs, unpack_dictionary

MAGIC = b"BLSEP001"


def split_separators(manifest, raw, level=3):
    text = raw.decode("utf-8", "surrogateescape")
    pattern = separator_pattern()
    marker = marker_for(text)
    runs = pattern.findall(text)
    count = Counter(runs)
    words = sorted(count, key=lambda word: (-count[word], word))
    mapping = {word: rank for rank, word in enumerate(words)}
    dtype = np.dtype("u1" if len(words) <= 256 else "<u2" if len(words) <= 65536 else "<u4")
    indices = np.fromiter((mapping[run] for run in runs), dtype=dtype, count=len(runs))
    normalized = pattern.sub(marker, text).encode("utf-8", "surrogateescape")
    compressor = zstd.ZstdCompressor(level=level, write_checksum=True)
    dictionary = compressor.compress(pack_dictionary(words))
    stream = compressor.compress(indices)
    meta = dict(manifest, marker=ord(marker), dtype=dtype.str, dictionary_bytes=len(dictionary),
                stream_bytes=len(stream), normalized_sha256=sha256(normalized).hexdigest())
    return meta, normalized, dictionary, stream


def prepare(args):
    manifest, raw = tokenize(args.source)
    meta, normalized, dictionary, stream = split_separators(manifest, raw)
    encoded = json.dumps(meta, ensure_ascii=False, separators=(",", ":")).encode()
    args.normalized.parent.mkdir(parents=True, exist_ok=True)
    args.sidecar.parent.mkdir(parents=True, exist_ok=True)
    with args.sidecar.open("xb") as file:
        file.write(HEADER.pack(MAGIC, len(encoded)))
        file.write(encoded)
        file.write(dictionary)
        file.write(stream)
    with args.normalized.open("xb") as file:
        file.write(normalized)
    return dict(source_bytes=manifest["bytes"], normalized_bytes=len(normalized),
                separator_sidecar_bytes=args.sidecar.stat().st_size,
                normalized_sha256=meta["normalized_sha256"])


def read_sidecar(path):
    with path.open("rb") as file:
        magic, size = HEADER.unpack(file.read(HEADER.size))
        if magic != MAGIC or size > path.stat().st_size - HEADER.size:
            raise ValueError("Invalid separator sidecar")
        meta = json.loads(file.read(size))
        dictionary = file.read(meta["dictionary_bytes"])
        stream = file.read(meta["stream_bytes"])
        if len(dictionary) != meta["dictionary_bytes"] or len(stream) != meta["stream_bytes"] or file.read(1):
            raise ValueError("Separator sidecar length differs from its header")
    return meta, dictionary, stream


def rebuild(args):
    started = time.perf_counter()
    meta, dictionary, stream = read_sidecar(args.sidecar)
    data = args.normalized.read_bytes()
    if sha256(data).hexdigest() != meta["normalized_sha256"]:
        raise ValueError("Normalized text differs from the sidecar")
    codec = zstd.ZstdDecompressor()
    words = unpack_dictionary(codec.decompress(dictionary, allow_extra_data=False))
    runs = np.frombuffer(codec.decompress(stream, allow_extra_data=False), dtype=meta["dtype"])
    raw = splice_runs(data.decode("utf-8", "surrogateescape"), words, runs, chr(meta["marker"]))
    restore(meta, memoryview(raw), args.output)
    return dict(bytes=len(raw), files=len(meta["files"]), sha256=meta["sha256"], verified=True,
                seconds=time.perf_counter() - started)


def evaluate(source, manifest, tokens, args, threshold, device):
    checkpoint = torch.load(source, map_location="cpu", weights_only=True)
    spec = checkpoint["spec"]
    if checkpoint["source_sha256"] != manifest["sha256"]:
        raise ValueError(f"Checkpoint {source} does not match its corpus")
    if spec["block"] % 2 or spec["stride"] != 2:
        raise ValueError("This paired comparison requires alternating anchor positions")
    options = dict(dtype=args.dtype, batch=args.batch, threads=4, confidence=threshold)
    model = build_model(spec, options, device)
    model.load_state_dict(checkpoint["state"])
    anchors, actual = split_tokens(tokens, spec)
    predicted, elapsed = infer(model, anchors, spec, options, tokens.size, device)
    return predicted == actual, predicted != spec["symbols"], elapsed


def metrics(correct, emitted, subset):
    count = correct[subset].size
    present = int(np.count_nonzero(emitted[subset]))
    right = int(np.count_nonzero(correct[subset]))
    return dict(targets=count, correct=right, emitted=present, accuracy=right / count if count else None,
                coverage=present / count if count else None,
                emitted_accuracy=right / present if present else None)


def score(args):
    meta, _, raw_vocab, raw_tokens = corpus_tokens(args.source)
    norm_meta, _, norm_vocab, norm_tokens = corpus_tokens(args.normalized)
    side, _, _ = read_sidecar(args.sidecar)
    if side["sha256"] != meta["sha256"] or side["normalized_sha256"] != norm_meta["sha256"]:
        raise ValueError("The sidecar and evaluation inputs differ")
    pattern = separator_pattern()
    delimiter_ids = np.asarray([bool(pattern.fullmatch(chr(int(cp)))) for cp in raw_vocab])
    separator = delimiter_ids[raw_tokens]
    first = separator.copy()
    first[1:] &= ~separator[:-1]
    mapped = np.flatnonzero(~separator | first)
    expected = np.where(separator[mapped], side["marker"], raw_vocab[raw_tokens[mapped]])
    if not np.array_equal(expected, norm_vocab[norm_tokens]):
        raise ValueError("The normalized-to-original character mapping differs")
    mapped_holes = mapped[1::2]
    norm_body = ~separator[mapped_holes]
    common = norm_body & (mapped_holes % 2 == 1)
    raw_common = mapped_holes[common] // 2
    device = torch.device("cuda", 0) if args.device == "cuda" else torch.device("cpu")
    result = dict(source_sha256=meta["sha256"], source_bytes=meta["bytes"],
                  raw_tokens=raw_tokens.size, normalized_tokens=norm_tokens.size, runs=[])
    for threshold in (0.0, 0.1):
        raw_hit, raw_emit, raw_time = evaluate(args.raw_checkpoint, meta, raw_tokens, args, threshold, device)
        norm_hit, norm_emit, norm_time = evaluate(args.normalized_checkpoint, norm_meta, norm_tokens,
                                                   args, threshold, device)
        result["runs"].append(dict(confidence=threshold,
            raw=dict(body=metrics(raw_hit, raw_emit, ~separator[1::2]),
                     separators=metrics(raw_hit, raw_emit, separator[1::2]),
                     all=metrics(raw_hit, raw_emit, slice(None)),
                     common_body=metrics(raw_hit[raw_common], raw_emit[raw_common], slice(None)),
                     inference_MB_s=meta["bytes"] / raw_time / 1e6),
            normalized=dict(body=metrics(norm_hit, norm_emit, norm_body),
                            placeholders=metrics(norm_hit, norm_emit, ~norm_body),
                            all=metrics(norm_hit, norm_emit, slice(None)),
                            common_body=metrics(norm_hit, norm_emit, common),
                            inference_MB_s=meta["bytes"] / norm_time / 1e6)))
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    prep = sub.add_parser("prepare")
    prep.add_argument("source", type=Path)
    prep.add_argument("normalized", type=Path)
    prep.add_argument("sidecar", type=Path)
    unprep = sub.add_parser("restore")
    unprep.add_argument("sidecar", type=Path)
    unprep.add_argument("normalized", type=Path)
    unprep.add_argument("output", type=Path)
    bench = sub.add_parser("score")
    bench.add_argument("source", type=Path)
    bench.add_argument("normalized", type=Path)
    bench.add_argument("sidecar", type=Path)
    bench.add_argument("raw_checkpoint", type=Path)
    bench.add_argument("normalized_checkpoint", type=Path)
    bench.add_argument("report", type=Path)
    bench.add_argument("--batch", type=int, default=512)
    bench.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    bench.add_argument("--dtype", choices=DTYPES, default="fp16")
    args = parser.parse_args()
    if args.command == "prepare" and (args.normalized.exists() or args.sidecar.exists()):
        parser.error("use new output paths for the normalized file and its sidecar")
    if args.command == "prepare" and any(path.resolve().is_relative_to(args.source.resolve())
                                         for path in (args.normalized, args.sidecar)):
        parser.error("write normalized data and its sidecar outside the input")
    if args.command == "score" and args.batch < 1:
        parser.error("batch must be positive")
    print(json.dumps({"prepare": prepare, "restore": rebuild, "score": score}[args.command](args)))


if __name__ == "__main__":
    main()
