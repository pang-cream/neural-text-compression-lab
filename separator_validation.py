"""Audit saved separator checkpoints against the original corpus."""
import argparse
from contextlib import nullcontext
from fcntl import LOCK_EX, flock
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import time

from context_codec import comparison_html, fresh
from corpus import compare, sorted_paths
from inference_report import html_table
from separator_ab import read_sidecar


def command(script, *args):
    return subprocess.check_output(
        [sys.executable, str(Path(__file__).with_name(script)), *map(str, args)], text=True)


def recovered_preview(source, restored):
    root, _, names = sorted_paths(source)
    eligible = [name for name in names if (root / name).stat().st_size >= 1024] or names
    count = min(6, len(eligible))
    rows = []
    for index in range(count):
        name = eligible[(2 * index + 1) * len(eligible) // (2 * count)]
        original = (root / name).read_bytes().decode("utf-8", "replace")
        recovered = (restored / name).read_bytes().decode("utf-8", "replace")
        offset = max(0, len(original) // 2 - 90)
        rows.append((f"{name} · 字符偏移 {offset:,}", original[offset:offset + 180],
                     recovered[offset:offset + 180]))
    table = html_table(("位置", "原文", "最终恢复文本"), rows)
    return ("<!doctype html><meta charset='utf-8'><title>原文与最终恢复对照</title>"
            "<style>body{font:14px system-ui;margin:16px}table{border-collapse:collapse;width:100%;"
            "table-layout:fixed}th,td{padding:8px;vertical-align:top;border-bottom:1px solid #ccc;"
            "white-space:pre-wrap;overflow-wrap:anywhere}th{background:#edf1f7}</style>"
            "<h2>原文与最终恢复对照</h2><p>由两份归档恢复，全文已逐字节核对。</p>" + table)


def validate(args, checkpoint, output, marker):
    quality = output / "quality.json"
    command("context_quality.py", args.normalized, checkpoint, "--batch", 512, "--dtype", "fp16",
            "--separator-codepoint", marker, "--thresholds", 0, 0.10, 0.60, "--output", quality)
    result = json.loads(quality.read_text(encoding="utf-8"))["models"][0]
    with TemporaryDirectory() as directory:
        root = Path(directory)
        archive = root / "main.blctx"
        normalized_root = root / "normalized"
        restored = root / "original"
        encoded = fresh("encode", args.normalized, checkpoint, archive, "--dtype", "fp16",
                        "--batch", 512, "--confidence", 0.10)
        decoded = fresh("decode", archive, normalized_root, "--samples", 6)
        normalized = normalized_root / args.normalized.name
        post = json.loads(command("separator_ab.py", "restore", args.sidecar, normalized, restored))
        verification = compare(args.source, restored)
        if verification["sha256"] != post["sha256"] or verification["bytes"] != post["bytes"]:
            raise ValueError("The source and archive manifests differ")
        original_html = output / "roundtrip.html"
        original_html.write_text(recovered_preview(args.source, restored), encoding="utf-8")
    display = args.normalized.read_bytes().decode("utf-8", "surrogateescape")
    for row in decoded["samples"]:
        start = row["token_offset"]
        row["original"] = display[start:start + row["size"]]
        for key in ("original", "predicted", "restored"):
            row[key] = (row[key].replace(chr(marker), "〈分隔〉")
                        .encode("utf-8", "replace").decode("utf-8"))
    (output / "prediction.html").write_text(comparison_html(decoded), encoding="utf-8")
    sidecar_bytes = args.sidecar.stat().st_size
    restore_seconds = decoded["decoded_bytes"] / (decoded["decode_MB_s"] * 1e6) + post["seconds"]
    result.update(encode=encoded, decode=decoded, verification=verification,
                  sidecar_bytes=sidecar_bytes, archive_bytes=encoded["archive_bytes"] + sidecar_bytes,
                  restore_MB_s=verification["bytes"] / restore_seconds / 1e6)
    (output / "result.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n",
                                        encoding="utf-8")
    return result


def wait_for_checkpoint(checkpoint, pid_file):
    while not checkpoint.is_file():
        pid = int(pid_file.read_text().strip())
        try:
            os.kill(pid, 0)
            state = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[-1].split()[0]
            if state == "Z":
                raise ProcessLookupError(pid)
        except (ProcessLookupError, FileNotFoundError) as error:
            if checkpoint.is_file():
                return
            raise RuntimeError(f"Training exited before producing {checkpoint}") from error
        time.sleep(10)


def percent(value):
    return f"{value:.2%}" if value is not None else "—"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("normalized", type=Path)
    parser.add_argument("sidecar", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("reports", type=Path)
    parser.add_argument("--epochs", type=int, nargs="+", required=True)
    parser.add_argument("--pid-file", type=Path, required=True)
    parser.add_argument("--device-lock", type=Path,
                        help="serialize benchmark work with other runs using this lock file")
    parser.add_argument("--workspace", required=True)
    parser.add_argument("--project", required=True)
    parser.add_argument("--name", required=True)
    args = parser.parse_args()
    if min(args.epochs) < 1:
        parser.error("epochs must be positive")
    marker = read_sidecar(args.sidecar)[0]["marker"]
    args.reports.mkdir(parents=True, exist_ok=True)
    import swanlab

    run = swanlab.init(workspace=args.workspace, project=args.project, experiment_name=args.name,
                       log_dir="work/logs/swanlab", mode="cloud",
                       config=dict(epochs=args.epochs, dtype="fp16", inference_batch=512, confidence=0.10))
    rows = []
    last = max(args.epochs)
    try:
        for epoch in sorted(set(args.epochs)):
            checkpoint = args.checkpoint if epoch == last else args.checkpoint.with_stem(
                f"{args.checkpoint.stem}.epoch{epoch}")
            wait_for_checkpoint(checkpoint, args.pid_file)
            folder = args.reports / f"epoch{epoch:04d}"
            folder.mkdir(exist_ok=True)
            saved = folder / "result.json"
            if saved.exists():
                result = json.loads(saved.read_text(encoding="utf-8"))
            else:
                with (args.device_lock.open("a") if args.device_lock else nullcontext()) as lock:
                    if lock is not None:
                        flock(lock, LOCK_EX)
                    result = validate(args, checkpoint, folder, marker)
            all_output, deployed, strict = result["results"]
            body = result["groups"]["body"][0]["masked_acc"]
            rows.append((epoch, percent(all_output["masked_acc"]), percent(body),
                         percent(deployed["coverage"]), percent(deployed["emitted_acc"]),
                         percent(deployed["masked_acc"]), percent(strict["coverage"]),
                         percent(strict["emitted_acc"]), f'{result["archive_bytes"]:,}',
                         f'{result["restore_MB_s"]:.2f}', "逐字节通过"))
            table = ("<!doctype html><meta charset='utf-8'>" +
                     html_table(("轮数", "全输出命中率", "正文全输出命中率", "0.10 覆盖率",
                                 "0.10 已输出准确率", "0.10 全部命中率", "0.60 覆盖率",
                                 "0.60 已输出准确率", "合计归档 B", "完整恢复 MB/s", "校验"), rows))
            (args.reports / "summary.html").write_text(table, encoding="utf-8")
            run.log({"results/小批量全文重建": swanlab.Html(table),
                     "restored/原文与最终恢复对照": swanlab.Html(folder / "roundtrip.html"),
                     "restored/归并原文与纠错前后": swanlab.Html(folder / "prediction.html")}, step=epoch)
            print(json.dumps(dict(epoch=epoch, exact=all_output["masked_acc"], body=body,
                                  archive_bytes=result["archive_bytes"], verified=True)), flush=True)
    finally:
        run.finish()


if __name__ == "__main__":
    main()
