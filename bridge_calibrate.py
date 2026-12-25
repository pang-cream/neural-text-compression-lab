"""Choose per-layer weight precision on an evenly spaced subset of fitted blocks."""
import argparse
import copy
import json
from pathlib import Path
import time

import numpy as np
import torch

from bridge_inference import device_for, load_model, pack_model, weight_group
from bridge_model import expert_ranges
from context_codec import build_model
from context_model import corpus_tokens


def grouped(model):
    groups = {}
    for name, param in model.named_parameters():
        groups.setdefault(weight_group(name, param), []).append(param)
    return groups


def packed_sizes(groups):
    formats = {4: (2, 1), 5: (8, 5), 6: (4, 3), 8: (1, 1)}
    sizes = {}
    for key, tensors in groups.items():
        sizes[key] = {}
        for bits, (stride, step) in formats.items():
            sizes[key][bits] = sum(4 * (t.shape[0] if t.ndim > 1 else 1) +
                                   (t.numel() + stride - 1) // stride * step for t in tensors)
    return sizes


@torch.no_grad()
def calibrate(args):
    started = time.perf_counter()
    meta, _, vocab, ids = corpus_tokens(args.source)
    checkpoint = torch.load(args.checkpoint, weights_only=True, map_location="cpu")
    spec = checkpoint["spec"]
    if (meta["sha256"] != checkpoint["source_sha256"] or spec.get("architecture") != "bridge"
            or spec.get("hint_bits") or checkpoint.get("vocabulary_order")):
        raise ValueError("Calibration needs an unhinted bridge fitted to this exact training file")
    device = device_for(args.device)
    full = build_model(spec, dict(dtype="fp16", threads=args.threads), device)
    full.load_state_dict(checkpoint["state"])
    del checkpoint
    experts, block = spec.get("experts", 1), spec["block"]
    ranges = expert_ranges((len(ids) + block - 1) // block, experts)
    selected = np.linspace(0, experts-1, min(experts, args.experts), dtype=int)
    marker = np.flatnonzero(vocab == args.marker)
    marker = int(marker[0]) if len(marker) else -1
    data = ids[:len(ids)//block*block].reshape(-1, block)
    cases = []
    for expert in selected:
        first, end = ranges[expert]
        end = min(end, len(data))
        if end <= first:
            continue
        positions = np.linspace(first, end-1, min(args.blocks, end-first), dtype=np.int64)
        block_ids = torch.from_numpy(positions).to(device)
        tokens = torch.from_numpy(data[positions].astype("int64")).to(device)
        reference = full[expert] if experts > 1 else full
        if reference.duplicate_signal or reference.address_width:
            from bridge_inference import address_ids
            last = ranges[expert][1]
            visible = ids[first*block:last*block:2]
            all_ids = address_ids(reference, visible, last-first, first, device)
            block_ids = all_ids[block_ids - first]
        network = copy.deepcopy(reference).to(device)
        if network.recurrent is not None:
            network.recurrent.flatten_parameters()
        tensors = grouped(network)
        choices = {}
        for bits in (4, 5, 6, 8):
            quantized = copy.deepcopy(reference)
            fmt = f"int{bits}"
            load_model(quantized, pack_model(reference, fmt), fmt)
            choices[bits] = grouped(quantized.to(device))
        cases.append((network, tensors, choices, block_ids, tokens))
    if not cases:
        raise ValueError("Calibration needs full training blocks")
    sizes = packed_sizes(cases[0][1])
    cache = {}

    def evaluate(plan):
        key = tuple(plan.items())
        if key in cache:
            return cache[key]
        totals = torch.zeros(5, device=device, dtype=torch.float64)
        for model, tensors, choices, positions, tokens in cases:
            for group, bits in plan.items():
                for dest, source in zip(tensors[group], choices[bits][group], strict=True):
                    dest.copy_(source)
            for begin in range(0, len(positions), args.batch):
                index = slice(begin, begin + args.batch)
                x = tokens[index]
                expected = x[:, 1::2].T.contiguous()
                logits = model(x[:, ::2].contiguous(), positions[index])
                correct = model.predict_scores(logits) == expected
                valid = expected != marker
                count = expected.numel()
                totals[0] += model.loss(logits, expected).double() * count
                totals[1] += correct.sum()
                totals[2] += count
                totals[3] += (correct & valid).sum()
                totals[4] += valid.sum()
        loss, hits, count, body_hits, body_count = totals.tolist()
        result = dict(bits=plan.copy(), mean_loss=loss / count, targets=int(count),
                      accuracy=hits / count, body_accuracy=body_hits / body_count if body_count else 1.0,
                      weight_bytes=experts * sum(sizes[name][bits] for name, bits in plan.items()))
        cache[key] = result
        return result

    baselines = [evaluate(dict.fromkeys(sizes, b)) for b in (8, 6, 5, 4)]
    current = baselines[0]
    path = [current]
    while True:
        choices = []
        for name, previous in current["bits"].items():
            if previous == 4:
                continue
            updated = current["bits"].copy()
            updated[name] = {8: 6, 6: 5, 5: 4}[previous]
            candidate = evaluate(updated)
            if min(candidate["accuracy"], candidate["body_accuracy"]) < args.target:
                continue
            gain = current["weight_bytes"] - candidate["weight_bytes"]
            if gain > 0:
                choices.append(((candidate["mean_loss"] - current["mean_loss"]) / gain, candidate))
        if not choices:
            break
        current = min(choices, key=lambda x: x[0])[1]
        path.append(current)
    return dict(**current, target=args.target, checkpoint=args.checkpoint.name,
                source_sha256=meta["sha256"], expert_ids=selected.tolist(), tested=len(cache),
                baselines=baselines, path=path, seconds=time.perf_counter()-started)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--experts", type=int, default=4, help="number of experts to sample")
    parser.add_argument("--blocks", type=int, default=1024, help="sampled blocks per expert")
    parser.add_argument("--target", type=float, default=0.995)
    parser.add_argument("--marker", type=int, default=30)
    parser.add_argument("--device", default="cuda", choices=("cpu", "cuda"))
    parser.add_argument("--batch", type=int, default=256)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if min(args.batch, args.threads, args.blocks, args.experts) < 1 or not 0 <= args.target <= 1:
        parser.error("Use positive dimensions and a target accuracy in [0, 1]")
    if (args.output.resolve().is_relative_to(args.source.resolve())
            or args.output.resolve() == args.checkpoint.resolve()):
        parser.error("Keep the output separate from training data and weights")
    result = calibrate(args)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({k: v for k, v in result.items() if k not in ("path", "baselines")}))


if __name__ == "__main__":
    main()
