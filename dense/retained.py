"""Code a predictor's retained low bits without storing a separate autoregressive GRU.

The trained predictor still receives its exact original IDs in text order.
All transforms below are inverted before the predictor is run at decode time.
"""
from hashlib import sha256
import lzma
from pathlib import Path
from tempfile import TemporaryDirectory
import time

import numpy as np

from dense.adaptive import BUILD, LOG, cpu_stream
from dense.ordering import arrange, make_index
from dense.permutation import permute
from dense.variants import fold, variant_stream


def encode(args, spec, parts, raw, vocab, tokens, hints, report):
    bits = spec["model"]["hint_bits"]
    n = 1 << bits
    if not 8 <= bits <= 13 or n > len(vocab) or spec["layout"] != "all-codes":
        raise ValueError("Retained mixing needs 8..13 bits and one code per character")
    if len(hints) != len(tokens) or int(hints.max()) >= n:
        raise ValueError("Invalid low IDs")
    LOG.mkdir(exist_ok=True, parents=True)
    start = time.perf_counter()
    cfg = dict(depth=bits, count=len(hints), memory=args.mix_memory, rate=args.mix_rate,
               features=args.features, symbol_sha256=sha256(hints).hexdigest())
    spec["hint_context"] = cfg
    order = make_index(tokens, raw, args.articles) if args.articles else b""
    if order:
        parts["order"] = lzma.compress(order)
    # The most frequent character sharing the low bits is the label for each hint.
    # Rare collisions are still decoded by the original predictor/correction coder.
    labels, codes, extra = vocab[:n], hints, None
    if args.fold:
        labels, codes, variants, extra = fold(labels, codes, args.fold)
        cfg.update(fold=args.fold, variant_memory=args.variant_memory)
    if args.order_policy:
        labels, codes, extra = permute(labels, codes, n+64, args.order_policy, extra)
        cfg["order_policy"] = args.order_policy
    if args.fold or args.order_policy:
        old_id = {cp: i for i, cp in enumerate(vocab[:n])}
        mapping = np.array([old_id[cp] for cp in labels], dtype="<u2")
        parts["hint_map"] = lzma.compress(mapping.tobytes())
    if args.fold:
        parts["variants"] = variant_stream(codes, labels, args.variant_memory, variants=variants,
                                           extras=extra)
    codes = arrange(codes, order)
    if args.reverse:
        cfg["reverse"] = True
        codes = codes[::-1]
    with TemporaryDirectory(dir=BUILD, prefix="retained-c-") as scratch:
        parts["hints"] = cpu_stream(codes.astype("<u2", copy=False).tobytes(), "c", cfg, report,
                                     Path(scratch), args.bit_budget)
        if args.bit_budget:
            from dense.budget import summarize
            report["bit_budget"] = summarize(Path(scratch)/"costs", raw, args.marker_codepoint,
                                             codes, order, args.reverse, len(parts["hints"]))
    cfg["payload_sha256"] = sha256(parts["hints"]).hexdigest()
    report.update(stream_seconds=time.perf_counter()-start,
                  stream_bits_per_token=8*len(parts["hints"])/len(hints))


def decode(spec, parts, vocab, report):
    cfg = spec["hint_context"]
    bits = cfg["depth"]
    if (spec["layout"] != "all-codes" or not 8 <= bits <= 13 or (1 << bits) > len(vocab)
            or bits != spec["model"]["hint_bits"] or not 15 <= cfg["memory"] <= 31
            or not 1 <= cfg["rate"] <= 500 or cfg["count"] != spec["tokens"]
            or cfg["payload_sha256"] != sha256(parts["hints"]).hexdigest()):
        raise ValueError("Invalid retained stream or digest")
    start = time.perf_counter()
    n = 1 << bits
    LOG.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=BUILD, prefix="retained-d-") as scratch:
        data = cpu_stream(parts["hints"], "d", cfg, report, Path(scratch))
    ids = np.frombuffer(data, dtype="<u2")
    if len(ids) != cfg["count"] or int(ids.max()) >= n:
        raise ValueError("Unexpected retained symbols")
    if cfg.get("reverse"):
        ids = ids[::-1]
    if "order" in parts:
        from dense.compact import index_bytes
        ids = arrange(ids, index_bytes(spec,parts), inverse=True)
    if cfg.get("fold") or cfg.get("order_policy"):
        from dense.compact import hint_permutation
        mapping = hint_permutation(spec,parts,n)
        if not np.array_equal(np.sort(mapping), np.arange(n)):
            raise ValueError("Invalid hint permutation")
        if cfg.get("fold"):
            ids = variant_stream(ids, vocab[mapping], cfg["variant_memory"], payload=parts["variants"])
        ids = mapping[ids]
    ids = np.require(ids, dtype="<u2", requirements=["C", "W"])
    if sha256(ids).hexdigest() != cfg["symbol_sha256"]:
        raise ValueError("Loss of conditioning IDs")
    report["stream_seconds"] = time.perf_counter()-start
    return ids
