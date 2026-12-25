"""Measure warm CUDA inference over every byte position in a trained corpus."""
import argparse
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
import torch

from codec import DTYPE_NAMES, Predictions
from corpus import tokenize


def predict_pass(pred, gpu_out, host_out):
    start, predicted, copied = (torch.cuda.Event(enable_timing=True) for _ in range(3))
    wall_start = perf_counter()
    start.record()
    for offset, guess in pred.device_batches(gpu_out.numel()):
        gpu_out[offset:offset + guess.numel()].copy_(guess)
    predicted.record()
    host_out.copy_(gpu_out, non_blocking=True)
    copied.record()
    copied.synchronize()
    return (start.elapsed_time(predicted) / 1000, predicted.elapsed_time(copied) / 1000,
            perf_counter() - wall_start)


def measure(args, checkpoint, actual, precision, batch, gpu_out, host_out):
    pred = Predictions(checkpoint["spec"], dict(dtype=precision, batch=batch, threads=args.threads),
                       "cuda")
    weights = pred.pack_weights(checkpoint["state"])
    pred.to_device()
    torch.cuda.reset_peak_memory_stats(pred.device)
    with torch.inference_mode():
        for offset, guess in pred.device_batches(actual.size, limit=args.warmup):
            gpu_out[offset:offset + guess.numel()].copy_(guess)
        torch.cuda.synchronize(pred.device)
        samples = [predict_pass(pred, gpu_out, host_out) for _ in range(args.repeats)]
    gpu, transfer, total = (median(times) for times in zip(*samples))
    wrong = int(np.count_nonzero(host_out.numpy() != actual))
    return dict(precision=precision, batch=batch, compute_dtype=str(pred.dtype),
                params=pred.param_count, weight_bytes=len(weights), source_bytes=actual.size,
                gpu_MB_s=actual.size / gpu / 1e6, host_MB_s=actual.size / total / 1e6,
                gpu_seconds=gpu, d2h_seconds=transfer, host_seconds=total,
                peak_gpu_MiB=pred.peak(), wrong_bytes=wrong, byte_acc=1 - wrong / actual.size,
                runs_seconds=[dict(gpu=g, d2h=d, host=t) for g, d, t in samples])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--batches", type=int, nargs="+", default=[512, 2048, 4096])
    parser.add_argument("--precisions", choices=DTYPE_NAMES, nargs="+", default=list(DTYPE_NAMES))
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--swanlab", choices=("disabled", "offline", "cloud"), default="disabled")
    parser.add_argument("--workspace")
    parser.add_argument("--project", default="bilstm-byte-codec")
    parser.add_argument("--name")
    args = parser.parse_args()
    if min(*args.batches, args.repeats, args.warmup, args.threads) < 1:
        parser.error("batch sizes, repeats, warmup and threads must be positive")
    if not torch.cuda.is_available():
        parser.error("the inference benchmark requires CUDA")
    meta, data = tokenize(args.source)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if not data or checkpoint["source_sha256"] != meta["sha256"]:
        parser.error("use the nonempty corpus corresponding to the checkpoint")

    actual = np.frombuffer(data, dtype=np.uint8)
    batches = sorted(set(args.batches))
    precisions = list(dict.fromkeys(args.precisions))
    config = dict(**checkpoint["spec"], batches=batches, precisions=precisions,
                  passes=args.repeats, warmup_batches=args.warmup, bytes=len(data),
                  input_sha256=meta["sha256"], params=checkpoint["train"]["params"],
                  gpu=torch.cuda.get_device_name(0))
    gpu_out = torch.empty(len(data), dtype=torch.uint8, device="cuda:0")
    host_out = torch.empty(len(data), dtype=torch.uint8, pin_memory=True)
    tracking = None
    if args.swanlab != "disabled":
        import swanlab
        tracking = swanlab.init(project=args.project, workspace=args.workspace,
                                experiment_name=args.name, mode=args.swanlab, config=config,
                                log_dir="work/logs/swanlab")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    results = []
    for batch in batches:
        for precision in precisions:
            result = measure(args, checkpoint, actual, precision, batch, gpu_out, host_out)
            results.append(result)
            print(json.dumps(result), flush=True)
            args.output.write_text(json.dumps(dict(config=config, results=results), indent=2) + "\n",
                                   encoding="utf-8")
        if tracking:
            from pyecharts import options as opts
            from pyecharts.charts import Line

            completed = sorted({row["batch"] for row in results})
            chart = Line().add_xaxis([str(value) for value in completed])
            for precision in precisions:
                series = [round(row["host_MB_s"], 2) for row in results if row["precision"] == precision]
                chart.add_yaxis(precision.upper(), series)
            chart.set_global_opts(xaxis_opts=opts.AxisOpts(name="batch / 块"),
                                  yaxis_opts=opts.AxisOpts(name="到主机 MB/s"))
            tracking.log({"throughput/推理吞吐": swanlab.ECharts(chart)}, step=batch)
    if tracking:
        tracking.finish()


if __name__ == "__main__":
    main()
