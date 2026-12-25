"""Measure predictive accuracy and coverage on the contextual codec's fitted corpus."""
import argparse
import json
from math import inf, log
from pathlib import Path

import numpy as np
import torch

from context_codec import build_model, prepare_inference, split_tokens
from context_model import corpus_tokens
from model import DTYPES


def accuracy_rows(thresholds, hits, covered, count):
    return [dict(confidence=threshold, matched=right, emitted=emitted, masked=count,
                 coverage=emitted / count if count else None,
                 masked_acc=right / count if count else None,
                 emitted_acc=right / emitted if emitted else None)
            for threshold, right, emitted in zip(thresholds, hits.tolist(), covered.tolist(), strict=True)]


def evaluate(checkpoint, manifest, tokens, options, thresholds, device, separator_id=None):
    item = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if item["source_sha256"] != manifest["sha256"]:
        raise ValueError(f"Checkpoint {checkpoint} does not match the fitted corpus")
    spec = item["spec"]
    if spec.get("architecture") in ("bridge", "residue"):
        raise ValueError("Use bridge_bench.py with the original corpus and this checkpoint")
    net = build_model(spec, options, device)
    net.load_state_dict(item["state"])
    anchors, targets = split_tokens(tokens, spec)
    expected = torch.from_numpy(targets.astype(np.int32)).to(device)
    cutoffs = torch.tensor([log(x) if x else -inf for x in thresholds], device=device)
    hits = torch.zeros(len(thresholds), dtype=torch.int64, device=device)
    covered = torch.zeros_like(hits)
    if separator_id is not None:
        separator_hits = torch.zeros_like(hits)
        separator_covered = torch.zeros_like(hits)
        high_hits = torch.zeros((), dtype=torch.int64, device=device)
        low_hits = torch.zeros_like(high_hits)
    batch = options["batch"]
    holes = net.hole_pos.numel()
    with torch.inference_mode():
        inputs, rows = prepare_inference(net, anchors, spec, options, tokens.size, device)
        for first in range(0, inputs.size(0), batch):
            ids = (rows + first).clamp_max(inputs.size(0) - 1)
            guess, log_confidence = net.top_ids(net(inputs[ids], ids), with_confidence=True)
            offset = first * holes
            target = expected[offset:offset + batch * holes]
            prediction = guess.T.reshape(-1)[:target.size(0)]
            correct = prediction == target
            emit = log_confidence.T.reshape(-1)[:target.size(0), None] >= cutoffs
            matched = correct[:, None] & emit
            hits += matched.sum(0)
            covered += emit.sum(0)
            if separator_id is not None:
                separator = (target == separator_id)[:, None]
                separator_hits += (matched & separator).sum(0)
                separator_covered += (emit & separator).sum(0)
                high_hits += (prediction // net.base == target // net.base).sum()
                low_hits += (prediction % net.base == target % net.base).sum()
    result = dict(checkpoint=checkpoint.name, spec=spec, epochs=item["train"]["completed_epochs"],
                  params=item["train"]["params"], source_sha256=manifest["sha256"],
                  results=accuracy_rows(thresholds, hits, covered, targets.size))
    if separator_id is not None:
        count = int(np.count_nonzero(targets == separator_id))
        result["groups"] = dict(
            body=accuracy_rows(thresholds, hits - separator_hits, covered - separator_covered,
                               targets.size - count),
            placeholder=accuracy_rows(thresholds, separator_hits, separator_covered, count))
        result["id_components"] = dict(high_accuracy=high_hits.item() / targets.size,
                                       low_accuracy=low_hits.item() / targets.size)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("checkpoints", type=Path, nargs="+")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--dtype", choices=DTYPES, default="fp16")
    parser.add_argument("--batch", type=int, default=512)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--separator-codepoint", type=int,
                        help="report body and placeholder accuracy for this Unicode codepoint in decimal")
    parser.add_argument("--thresholds", type=float, nargs="+",
                        default=[0, .05, .10, .15, .20, .30, .40, .50, .60, .70, .80, .90])
    args = parser.parse_args()
    if args.batch < 1 or args.threads < 1 or any(not 0 <= p <= 1 for p in args.thresholds):
        parser.error("batch and threads must be positive and thresholds must fall in [0, 1]")
    device = torch.device("cuda", 0) if args.device == "cuda" else torch.device("cpu")
    manifest, _, alphabet, tokens = corpus_tokens(args.source)
    separator_id = None
    if args.separator_codepoint is not None:
        matches = np.flatnonzero(alphabet == args.separator_codepoint)
        if not matches.size:
            parser.error("the separator codepoint does not occur in the corpus")
        separator_id = int(matches[0])
    options = dict(dtype=args.dtype, batch=args.batch, threads=args.threads)
    results = [evaluate(path, manifest, tokens, options, sorted(set(args.thresholds)), device, separator_id)
               for path in args.checkpoints]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(dict(options=options, models=results), indent=2) + "\n",
                           encoding="utf-8")


if __name__ == "__main__":
    main()
