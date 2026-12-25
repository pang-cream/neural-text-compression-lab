"""Give characters with dissimilar neighbors the same low-bit code."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import time

import numpy as np

from corpus import tokenize
from tokenizer import frequency_tokens, reorder_tokens


def features(tokens, codes, symbols, buckets, distance):
    """Square roots of both empirical neighbor distributions for each character."""
    past = tokens[:-distance]
    future = tokens[distance:]
    out = []
    for targets, neighbors in ((future, past), (past, future)):
        keys = targets.astype(np.int32) * buckets + codes[neighbors]
        hist = np.bincount(keys, minlength=symbols * buckets).reshape(symbols, buckets)
        prob = hist.astype(np.float32) / np.maximum(1, hist.sum(1, keepdims=True)).astype(np.float32)
        out.append(np.sqrt(prob))
    return out


def assign(tokens, symbols, bits, rounds, distance):
    """Hold the first frequency tier fixed and optimally permute each later tier."""
    from scipy.optimize import linear_sum_assignment

    buckets = 1 << bits
    weights = np.sqrt(np.bincount(tokens).astype(np.float32))
    order = np.arange(symbols)
    for _ in range(rounds):
        codes = (np.argsort(order) % buckets).astype(np.uint16)
        matrices = [x for d in range(1, distance + 1)
                    for x in features(tokens, codes, symbols, buckets, d)]
        for start in range(buckets, symbols, buckets):
            width = min(buckets, symbols - start)
            indices = np.arange(start, start + width)
            # Product of Bhattacharyya coefficients estimates pairwise confusion.
            cost = np.ones((width, start), dtype=np.float32)
            for matrix in matrices:
                cost *= matrix[indices] @ matrix[:start].T
            cost *= weights[:start][None, :]
            cost *= weights[indices, None]
            by_bucket = cost[:, order[:start]].reshape(width, -1, buckets).sum(axis=1)
            row, bucket = linear_sum_assignment(by_bucket[:, :width])
            order[start + bucket] = indices[row]
    return order


def diagnostic(tokens, bits):
    """Measure one-neighbor ambiguity without claiming this fitted table is a model."""
    buckets = 1 << bits
    codes = tokens % buckets
    out = {"prior": float(np.mean(tokens < buckets))}
    for name, y, x in (("left", tokens[1:], codes[:-1]), ("right", tokens[:-1], codes[1:])):
        rows = (int(tokens.max()) + buckets) // buckets
        key = y.astype(np.int32) * buckets + x
        hist = np.bincount(key, minlength=rows * buckets * buckets)
        out[name] = float(hist.reshape(rows, -1).max(0).sum() / len(y))
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--bits", type=int, default=8, choices=range(4, 12))
    parser.add_argument("--rounds", type=int, default=2)
    parser.add_argument("--distance", type=int, default=1, choices=(1, 2))
    args = parser.parse_args()
    if args.output.resolve().is_relative_to(args.source.resolve()) or args.rounds < 1:
        parser.error("Write outside the corpus and choose a positive iteration count")
    start = time.perf_counter()
    meta, raw = tokenize(args.source)
    alphabet, tokens = frequency_tokens(raw)
    if len(alphabet) <= 1 << args.bits or len(alphabet) > 65535:
        parser.error("The code width requires a larger vocabulary with at most 65,535 symbols")
    order = assign(tokens, len(alphabet), args.bits, args.rounds, args.distance)
    vocab, changed = reorder_tokens(alphabet, tokens, order)
    stats = dict(source_sha256=meta["sha256"], bits=args.bits, rounds=args.rounds,
                 distance=args.distance, symbols=len(alphabet),
                 permutation_sha256=sha256(order.astype("<u2")).hexdigest(),
                 before=diagnostic(tokens, args.bits), after=diagnostic(changed, args.bits),
                 seconds=time.perf_counter() - start)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(dict(stats, order=order.tolist(), codepoints=vocab.tolist())) + "\n")
    print(json.dumps(stats))


if __name__ == "__main__":
    main()
