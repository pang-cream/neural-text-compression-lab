"""Measure inherent anchor ambiguity and low-bit priors on the same training corpus."""
import argparse
import json
from pathlib import Path

import numpy as np

from context_table import first_occurrences, fit_interleaved, set_modes
from corpus import tokenize
from tokenizer import frequency_tokens


def collisions(tokens, symbols, block, experts, rows):
    """Identical visible inputs within the same expert must produce identical outputs."""
    count = (len(tokens) + block - 1) // block
    if not 1 <= experts <= count:
        raise ValueError("Every expert must have at least one block")
    ids = np.full(count * block, symbols, dtype="<u2")
    ids[:len(tokens)] = tokens
    matrix = ids.reshape(count, block)
    visible = matrix[:, ::2].copy()
    if rows < symbols:
        visible = np.where(visible == symbols, rows, visible % rows).astype("<u2")
    targets = matrix[:, 1::2]
    keys = np.empty((count, visible.shape[1] + 1), dtype="<u2")
    keys[:, 1:] = visible
    for i in range(experts):
        keys[i * count // experts:(i + 1) * count // experts, 0] = i
    records = keys.view(np.dtype(("V", keys.shape[1] * 2))).ravel()
    _, inverse, counts = np.unique(records, return_inverse=True, return_counts=True)
    repeated = counts[inverse] > 1
    indices = np.flatnonzero(repeated)
    duplicate_targets = targets[repeated]
    groups = np.unique(inverse[indices], return_inverse=True)[1]
    slots = groups[:, None] * (block // 2) + np.arange(block // 2)
    valid = duplicate_targets != symbols
    labels = np.zeros(int(slots.max(initial=0)) + 1, dtype="<u2")
    set_modes(labels, slots[valid], duplicate_targets[valid])
    different = (labels[slots] != duplicate_targets) & valid
    errors = int(different.sum())
    return dict(experts=experts, embedding_rows=rows, blocks=count,
                repeated_blocks=int(repeated.sum()), repeated_groups=int(np.count_nonzero(counts > 1)),
                minimum_errors=errors, maximum_accuracy=1 - errors / (len(tokens) // 2),
                examples=indices[different.any(axis=1)][:6].tolist())


def priors(data, marker, bits):
    count = 1 << bits
    rows = int(data.max()) // count + 1
    distribution = np.bincount(data, minlength=rows * count).reshape(rows, count)
    labels = (distribution.argmax(0) * count + np.arange(count)).astype("<u2")
    codes = data % count
    correct = labels[codes] == data
    body = data != marker
    counts = distribution.sum(axis=0)
    freq = counts[counts > 0] / len(codes)
    return dict(bits=bits, accuracy=float(correct.mean()), body=float(correct[body].mean()) if body.any() else None,
                entropy=float(-np.sum(freq * np.log2(freq))))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("normalized", type=Path)
    parser.add_argument("report", type=Path)
    parser.add_argument("--block", type=int, default=64)
    parser.add_argument("--marker", type=int, default=30)
    parser.add_argument("--experts", type=int, nargs="+", default=[1, 16, 32])
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--tables", action="store_true")
    args = parser.parse_args()
    if (args.report.resolve().is_relative_to(args.normalized.resolve()) or args.block < 2
            or args.block % 2 or args.threads < 1 or (args.tables and args.block != 64)):
        parser.error("Use an even block (64 for --tables) and write outside the input")
    manifest, data = tokenize(args.normalized)
    vocab, tokens = frequency_tokens(data)
    if len(tokens) < 2 or len(vocab) > 65535:
        parser.error("Use a corpus with at least two positions and no more than 65,535 symbols")
    anchors, actual = tokens[::2].copy(), tokens[1::2].copy()
    markers = np.flatnonzero(vocab == args.marker)
    marker = int(markers[0]) if markers.size else -1
    out = dict(normalized_sha256=manifest["sha256"], tokens=len(tokens), symbols=len(vocab),
               targets=len(actual), body=int(np.count_nonzero(actual != marker)))
    out["collisions"] = [collisions(tokens, len(vocab), args.block, experts,
                                    len(vocab) if experts == 1 else min(4096, len(vocab)))
                         for experts in args.experts]
    out["prior_odd"] = [priors(actual, marker, bits) for bits in (0, 4, 5, 6, 7, 8, 9, 10)]
    out["prior_all"] = [priors(tokens, marker, bits) for bits in (7, 8, 9)]
    if args.tables:
        out["tables"] = []
        body = actual != marker
        for neighbors in range(1, 9):
            leaders = first_occurrences(anchors, len(actual), neighbors, args.threads)
            _, predicted, stats = fit_interleaved(actual, leaders, len(vocab))
            correct = actual == predicted
            stats.update(neighbors=neighbors, accuracy=float(correct.mean()),
                         body=float(correct[body].mean()) if body.any() else None)
            out["tables"].append(stats)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out["collisions"]))


if __name__ == "__main__":
    main()
