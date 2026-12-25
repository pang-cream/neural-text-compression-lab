"""Measure archive size, fresh-process restore throughput and byte equality."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import time

import numpy as np

from corpus import sorted_paths
from codec import DTYPE_NAMES


def run(*args, allowed=(0,)):
    start = time.perf_counter()
    codec = Path(__file__).with_name("codec.py")
    process = subprocess.run([sys.executable, str(codec), *map(str, args)],
                             stdout=subprocess.PIPE, text=True)
    elapsed = time.perf_counter() - start
    if process.returncode not in allowed:
        raise SystemExit(process.returncode)
    return json.loads(process.stdout), elapsed


def measure(source, work, mode, args):
    archive = work / f"{mode}.blstm"
    dest = work / mode
    options = []
    if mode != "zstd":
        options = ["--checkpoint", args.checkpoint, "--device", args.device,
                   "--dtype", args.dtype, "--batch", args.batch, "--threads", args.threads]
    result, elapsed = run("encode", source, archive, "--mode", mode, "--level", args.level,
                          *options, allowed=(0, 2))
    result["encode_process_seconds"] = elapsed
    if result["packed"]:
        result["encode_process_MB_s"] = result["source_bytes"] / elapsed / 1e6
        decoded, elapsed = run("decode", archive, dest, "--device", args.device)
        verification, _ = run("verify", source, dest)
        if verification["sha256"] != decoded["sha256"]:
            raise ValueError("Verification SHA-256 differs from decoder SHA-256")
        result.update(decode_seconds=decoded["decode_seconds"], decode_process_seconds=elapsed,
                      decode_process_MB_s=result["source_bytes"] / elapsed / 1e6,
                      decode_predict_seconds=decoded["decode_predict_seconds"],
                      decode_MB_s=decoded["decode_MB_s"], verified=verification["verified"],
                      restored_byte_acc=1.0 if verification["bytes"] else None,
                      files_verified=verification["files"],
                      decode_peak_gpu_MiB=decoded["decode_peak_gpu_MiB"],
                      sha256=decoded["sha256"])
    return result


def sample_restored(source, root, count):
    source, _, _ = sorted_paths(source)
    _, _, names = sorted_paths(root)
    names = [name for name in names if (root / name).stat().st_size]
    count = min(count, len(names))
    samples = []
    span = max(1, count - 1)
    for index in range(count):
        position = index * (len(names) - 1) // span
        name = names[position]
        size = (root / name).stat().st_size
        offset = index * max(0, size - 512) // span
        with (source / name).open("rb") as original, (root / name).open("rb") as restored:
            original.seek(offset)
            restored.seek(offset)
            left, right = original.read(512), restored.read(512)
        skip = next((i for i, value in enumerate(left[:4]) if value & 0xc0 != 0x80), 0)
        left, right = left[skip:], right[skip:]
        samples.append(dict(path=name, offset=offset + skip, length=len(left),
                            original=left.decode("utf-8", errors="replace")[:120],
                            restored=right.decode("utf-8", errors="replace")[:120]))
    return samples


def add_raw_predictions(source, work, mode, samples, device):
    if not samples or mode == "zstd":
        return
    root, _, _ = sorted_paths(source)
    request_file = work / "preview-ranges.json"
    request_file.write_text(json.dumps(
        [{key: row[key] for key in ("path", "offset", "length")} for row in samples]), encoding="utf-8")
    result, _ = run("preview", work / f"{mode}.blstm", request_file, "--device", device)
    for row, prediction in zip(samples, result["predictions"], strict=True):
        guess = bytes.fromhex(prediction)
        with (root / row["path"]).open("rb") as original:
            original.seek(row["offset"])
            actual = original.read(row["length"])
        matches = int(np.count_nonzero(np.frombuffer(actual, dtype=np.uint8) ==
                                       np.frombuffer(guess, dtype=np.uint8)))
        row.update(predicted=guess.decode("utf-8", errors="replace")[:120],
                   predicted_hex=guess[:16].hex(" "), original_hex=actual[:16].hex(" "),
                   raw_matches=matches)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--mode", choices=("all", "xor", "weights", "zstd"), default="all")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--dtype", choices=DTYPE_NAMES, default="fp32")
    parser.add_argument("--batch", type=int, default=256)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--level", type=int, default=3)
    parser.add_argument("--swanlab", choices=("disabled", "offline", "cloud"), default="disabled")
    parser.add_argument("--project", default="bilstm-byte-codec")
    parser.add_argument("--workspace")
    parser.add_argument("--name")
    parser.add_argument("--samples", type=int, default=0,
                        help="number of original/model prediction/verified restore previews")
    args = parser.parse_args()
    if args.samples < 0:
        parser.error("--samples must be nonnegative")
    if args.mode != "zstd" and args.checkpoint is None:
        parser.error("--checkpoint is required for neural modes")
    modes = ("zstd", "xor", "weights") if args.mode == "all" else (args.mode,)
    result = dict(dtype=args.dtype, batch=args.batch, device=args.device,
                  zstd_level=args.level, runs={})
    with TemporaryDirectory() as work:
        for mode in modes:
            result["runs"][mode] = measure(args.source, Path(work), mode, args)
        if args.samples:
            for mode in ("xor", "weights", "zstd"):
                if result["runs"].get(mode, {}).get("verified"):
                    result["sample_mode"] = mode
                    result["samples"] = sample_restored(args.source, Path(work) / mode, args.samples)
                    add_raw_predictions(args.source, Path(work), mode, result["samples"], args.device)
                    break
    text = json.dumps(result, ensure_ascii=False, indent=2) + "\n"
    print(text, end="")
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text, encoding="utf-8")
    if args.swanlab != "disabled":
        import swanlab
        from inference_report import html_table, preview_html

        rows = []
        for mode, report in result["runs"].items():
            rate = report.get("decode_MB_s")
            rows.append([mode, report.get("params", 0), report.get("weight_bytes", 0),
                         report.get("archive_bytes", "—"), report.get("files_verified", "—"),
                         f"{rate:.2f}" if rate is not None else "—",
                         "通过" if report.get("verified") else "未打包"])
        headings = ("模式", "参数量", "权重 B", "归档 B", "校验文件数", "完整解码 MB/s", "全文校验")
        table = "<!doctype html><meta charset='utf-8'>" + html_table(headings, rows)
        tracking = swanlab.init(project=args.project, workspace=args.workspace,
                                experiment_name=args.name, mode=args.swanlab,
                                log_dir="work/logs/swanlab",
                                config={k: v for k, v in result.items() if k not in ("runs", "samples")}
                                | {"results": result["runs"]})
        metrics = {"results/恢复对照表": swanlab.Html(table)}
        if result.get("samples"):
            metrics["restored/原文预测恢复对照"] = swanlab.Html(preview_html(result["samples"]))
        tracking.log(metrics, step=1)
        tracking.finish()


if __name__ == "__main__":
    main()
