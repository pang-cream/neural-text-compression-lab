"""Compare warm full-corpus inference using the same path as the contextual decoder."""
import argparse
import json
from pathlib import Path
from statistics import median

import numpy as np
import torch

from context_codec import build_model, infer, split_tokens
from context_model import corpus_tokens
from model import DTYPES, peak_mib


def measure(args, checkpoint, manifest, tokens, device):
    item = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if item["source_sha256"] != manifest["sha256"]:
        raise ValueError(f"Checkpoint {checkpoint} does not match the corpus")
    spec = item["spec"]
    anchors, _ = split_tokens(tokens, spec)
    trials = []
    for batch in args.batches:
        options = dict(dtype=args.dtype, batch=batch, threads=args.threads, confidence=args.confidence)
        model = build_model(spec, options, device)
        model.load_state_dict(item["state"])
        warm, _ = infer(model, anchors, spec, options, tokens.size, device)
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        times = []
        for _ in range(args.repeats):
            result, elapsed = infer(model, anchors, spec, options, tokens.size, device)
            if not np.array_equal(warm, result):
                raise ValueError(f"Inference is inconsistent for {checkpoint} at batch {batch}")
            times.append(elapsed)
        trials.append(dict(batch=batch, median_MB_s=manifest["bytes"] / median(times) / 1e6,
                           source_MB_s=[manifest["bytes"] / elapsed / 1e6 for elapsed in times],
                           peak_gpu_MiB=peak_mib(device)))
    return dict(checkpoint=checkpoint.name, spec=spec, params=item["train"]["params"],
                epochs=item["train"]["completed_epochs"], train_seconds=item["train"]["seconds"],
                training_peak_gpu_MiB=item["train"]["peak_gpu_MiB"], trials=trials)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("checkpoints", type=Path, nargs="+")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--dtype", choices=DTYPES, default="fp16")
    parser.add_argument("--batches", type=int, nargs="+", default=[512, 2048])
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--confidence", type=float, default=0.10)
    args = parser.parse_args()
    if min(*args.batches, args.repeats, args.threads) < 1 or not 0 <= args.confidence <= 1:
        parser.error("positive batch, repeats and threads and a confidence in [0, 1] are required")
    device = torch.device("cuda", 0) if args.device == "cuda" else torch.device("cpu")
    manifest, _, _, tokens = corpus_tokens(args.source)
    options = dict(dtype=args.dtype, batches=args.batches, repeats=args.repeats, confidence=args.confidence,
                   bytes=manifest["bytes"], sha256=manifest["sha256"],
                   gpu=torch.cuda.get_device_name(device) if device.type == "cuda" else None)
    models = []
    args.output.parent.mkdir(parents=True, exist_ok=True)
    for path in args.checkpoints:
        result = measure(args, path, manifest, tokens, device)
        models.append(result)
        print(json.dumps(result), flush=True)
        args.output.write_text(json.dumps(dict(options=options, models=models), indent=2) + "\n",
                               encoding="utf-8")


if __name__ == "__main__":
    main()
