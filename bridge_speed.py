"""Sweep deployment batches for an archived neural model, without reusing its edits."""
import argparse
import gc
from hashlib import sha256
import json
from pathlib import Path
from statistics import median
import time

import numpy as np
import torch

from bridge_codec import accuracy, body_alphabet, load_archive, unpack
from bridge_inference import device_for, load_model, neural_predict
from context_codec import build_model
from corpus import tokenize
from model import peak_mib, runtime_signature, synchronize
from tokenizer import codepoint_ids


def benchmark(args):
    spec, parts = load_archive(args.archive)
    if spec["mode"] != "bridge":
        raise ValueError("Use a neural bridge archive")
    manifest = json.loads(unpack(parts["manifest"]))
    meta, raw = tokenize(args.source)
    if meta["sha256"] != manifest["normalized_sha256"]:
        raise ValueError("Use the exact training input, normalized if the archive uses placeholder tokens")
    alphabet, ids = codepoint_ids(raw)
    vocab = np.frombuffer(unpack(parts["vocab"]), dtype="<u4")
    if not np.array_equal(alphabet, np.sort(vocab)):
        raise ValueError("Vocabulary mismatch")
    tokens = np.argsort(vocab).astype("<u2")[ids]
    whole = spec["layout"] == "all-codes"
    anchors = None if whole else tokens[::2].copy()
    actual = tokens if whole else tokens[1::2].copy()
    bits = spec["model"].get("hint_bits", 0)
    hints = actual % (1 << bits) if bits else None
    body = body_alphabet(vocab, spec)
    device = device_for(spec["runtime"]["device"])
    net = build_model(spec["model"], spec, device)
    if runtime_signature(device, spec["threads"]) != spec["runtime"]:
        raise ValueError("Run inference on the deployment device")
    weights = unpack(parts["weights"]) if spec.get("compress_weights") else parts["weights"]
    load_model(net, weights, spec["precision"], spec.get("weight_plan"), spec.get("weight_layout", "packed"))
    del parts, weights
    rows = []
    for batch in args.batches:
        times, pipeline = [], []
        label = dict(batch=batch)
        measured = dict(spec, batch=batch, compute=args.compute or spec.get("compute", "fp16"))
        try:
            net.cpu()
            if device.type == "cuda":
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats(device)
            for index in range(args.repeats + 1):
                synchronize(device)
                start = time.perf_counter()
                prediction, elapsed = neural_predict(net, anchors, hints, len(actual), measured, device)
                wall = time.perf_counter() - start
                digest = sha256(prediction).hexdigest()
                if not index:
                    label["prediction_sha256"] = digest
                    label.update(accuracy(actual, prediction, body))
                else:
                    if label["prediction_sha256"] != digest:
                        raise ValueError(f"Unstable predictions at batch {batch}")
                    times.append(elapsed)
                    pipeline.append(wall)
            label.update(seconds=times, prediction_MB_s=manifest["bytes"]/median(times)/1e6,
                         with_preparation_MB_s=manifest["bytes"]/median(pipeline)/1e6,
                         peak_gpu_MiB=peak_mib(device))
        except torch.cuda.OutOfMemoryError:
            label["skipped"] = "out of memory"
            net.cpu()
            gc.collect()
            torch.cuda.empty_cache()
        rows.append(label)
        print(json.dumps(label), flush=True)
    return dict(model=spec["model"], precision=spec["precision"], archive=args.archive.name,
                compute=args.compute or spec.get("compute", "fp16"), stage="character_predictor_only",
                source_bytes=manifest["bytes"], source_sha256=manifest["sha256"],
                runtime=spec["runtime"], repeats=args.repeats, batches=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--batches", type=int, nargs="+", default=[256, 512, 768, 1024])
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--compute", choices=("fp16", "bf16", "fp32"),
                        help="override the arithmetic for this standalone sweep, never reuse old edits")
    args = parser.parse_args()
    if min(*args.batches, args.repeats) <= 0:
        parser.error("Use positive batches and repeats")
    if (args.output.resolve().is_relative_to(args.source.resolve())
            or args.output.resolve() == args.archive.resolve()):
        parser.error("Keep the output separate from data and archive")
    result = benchmark(args)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
