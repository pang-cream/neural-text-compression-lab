"""Validate saved epoch snapshots while training runs in a separate process."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from inference_report import html_table, preview_html


def wait_for(path, pid_file):
    while not path.is_file():
        if pid_file:
            pid = int(pid_file.read_text().strip())
            try:
                os.kill(pid, 0)
            except ProcessLookupError as error:
                raise RuntimeError(f"Training stopped before creating {path}") from error
        time.sleep(5)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("checkpoint", type=Path, help="checkpoint for the final epoch")
    parser.add_argument("--epochs", type=int, nargs="+", required=True)
    parser.add_argument("--pid-file", type=Path)
    parser.add_argument("--batch", type=int, default=4096)
    parser.add_argument("--dtype", default="fp16")
    parser.add_argument("--samples", type=int, default=6)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--log-dir", type=Path, required=True)
    parser.add_argument("--swanlab", choices=("disabled", "offline", "cloud"), default="disabled")
    parser.add_argument("--workspace")
    parser.add_argument("--project", default="bilstm-byte-codec")
    parser.add_argument("--name")
    args = parser.parse_args()
    epochs = sorted(set(args.epochs))
    if min(*epochs, args.batch) < 1 or args.samples < 1:
        parser.error("epochs, batch and samples must be positive")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.log_dir.mkdir(parents=True, exist_ok=True)
    tracking = None
    rows = []
    for epoch in epochs:
        checkpoint = args.checkpoint if epoch == epochs[-1] else args.checkpoint.with_stem(
            f"{args.checkpoint.stem}.epoch{epoch}")
        wait_for(checkpoint, args.pid_file)
        report_path = args.output_dir / f"epoch{epoch:04d}.json"
        command = [sys.executable, str(Path(__file__).with_name("benchmark.py")), str(args.source),
                   "--checkpoint", str(checkpoint), "--mode", "xor", "--device", "cuda",
                   "--dtype", args.dtype, "--batch", str(args.batch), "--samples", str(args.samples),
                   "--output", str(report_path)]
        with (args.log_dir / f"epoch{epoch:04d}.log").open("w", encoding="utf-8") as log:
            subprocess.run(command, check=True, stdout=log, stderr=subprocess.STDOUT)
        report = json.loads(report_path.read_text(encoding="utf-8"))
        result = report["runs"]["xor"]
        if not result["verified"]:
            raise RuntimeError(f"Full verification failed at epoch {epoch}")
        rows.append((epoch, f'{result["byte_acc"]:.4%}', f'{result["payload_bytes"]:,}',
                     f'{result["archive_bytes"]:,}', result["files_verified"],
                     f'{result["restored_byte_acc"]:.0%}'))
        print(json.dumps(dict(epoch=epoch, byte_acc=result["byte_acc"],
                              restored_byte_acc=result["restored_byte_acc"],
                              payload_bytes=result["payload_bytes"],
                              archive_bytes=result["archive_bytes"], verified=result["verified"])),
              flush=True)
        preview = preview_html(report["samples"], f"第 {epoch} 轮 · {args.dtype.upper()} batch {args.batch}")
        (args.output_dir / f"epoch{epoch:04d}.html").write_text(preview, encoding="utf-8")
        headings = ("轮数", "全文预测准确率", "纠错流 B", "归档 B", "校验文件", "恢复准确率")
        table = "<!doctype html><meta charset='utf-8'>" + html_table(headings, rows)
        (args.output_dir / "summary.html").write_text(table, encoding="utf-8")
        if args.swanlab != "disabled":
            import swanlab
            if tracking is None:
                tracking = swanlab.init(project=args.project, workspace=args.workspace,
                                        experiment_name=args.name, log_dir="work/logs/swanlab",
                                        mode=args.swanlab, config=dict(epochs=epochs, batch=args.batch,
                                                                      dtype=args.dtype, params=result["params"]))
            tracking.log({"results/历轮全文校验": swanlab.Html(table),
                          "restored/原文预测恢复对照": swanlab.Html(preview)}, step=epoch)
    if tracking:
        tracking.finish()


if __name__ == "__main__":
    main()
