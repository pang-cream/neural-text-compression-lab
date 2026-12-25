"""Validate contextual checkpoints and publish aligned prediction samples."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from inference_report import html_table


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("checkpoint", type=Path, help="final epoch checkpoint")
    parser.add_argument("--epochs", nargs="+", required=True, type=int)
    parser.add_argument("--pid-file", required=True, type=Path)
    parser.add_argument("--reports", required=True, type=Path)
    parser.add_argument("--logs", required=True, type=Path)
    parser.add_argument("--batch", type=int, default=512)
    parser.add_argument("--confidence", type=float, default=0.1)
    parser.add_argument("--workspace")
    parser.add_argument("--project", default="bilstm-byte-codec")
    parser.add_argument("--name", default="contextual-codepoint-validation")
    args = parser.parse_args()
    epochs = sorted(set(args.epochs))
    if min(*epochs, args.batch) < 1 or not 0 <= args.confidence <= 1:
        parser.error("positive epochs and batch and a confidence in [0, 1] are required")
    args.reports.mkdir(parents=True, exist_ok=True)
    args.logs.mkdir(parents=True, exist_ok=True)
    tracking = None
    rows = []
    for epoch in epochs:
        checkpoint = args.checkpoint if epoch == epochs[-1] else args.checkpoint.with_stem(
            f"{args.checkpoint.stem}.epoch{epoch}")
        while not checkpoint.is_file():
            pid = int(args.pid_file.read_text().strip())
            try:
                os.kill(pid, 0)
            except ProcessLookupError as error:
                raise RuntimeError(f"Training ended before {checkpoint} was saved") from error
            time.sleep(5)
        report = args.reports / f"epoch{epoch:04d}.json"
        command = [sys.executable, str(Path(__file__).with_name("context_codec.py")), "bench",
                   str(args.source), str(checkpoint), str(report), "--dtype", "fp16",
                   "--batch", str(args.batch), "--confidence", str(args.confidence), "--samples", "6"]
        with (args.logs / f"epoch{epoch:04d}.log").open("w", encoding="utf-8") as log:
            subprocess.run(command, check=True, stdout=log, stderr=subprocess.STDOUT)
        result = json.loads(report.read_text(encoding="utf-8"))
        if not result["verification"]["verified"]:
            raise RuntimeError(f"Full verification failed at epoch {epoch}")
        encode, decode = result["encode"], result["decode"]
        present = encode["masked_count"] - encode["missing_chars"]
        accuracy = encode["matched_masked_chars"] / present if present else 0.0
        coverage = present / encode["masked_count"]
        all_accuracy = encode["matched_masked_chars"] / encode["masked_count"]
        rows.append((epoch, f'{encode["missing_chars"]:,}', f'{encode["substituted_chars"]:,}',
                     f'{coverage:.2%}', f'{accuracy:.2%}', f'{all_accuracy:.2%}',
                     f'{encode["anchor_bytes"]:,}', f'{encode["correction_bytes"]:,}',
                     f'{encode["archive_bytes"]:,}', f'{decode["inference_MB_s"]:.2f}', "逐字节通过"))
        print(json.dumps(dict(epoch=epoch, missing_chars=encode["missing_chars"],
                              substituted_chars=encode["substituted_chars"],
                              coverage=coverage, emitted_char_acc=accuracy, all_masked_acc=all_accuracy,
                              archive_bytes=encode["archive_bytes"], zstd_archive_bytes=result["zstd_archive_bytes"],
                              inference_MB_s=decode["inference_MB_s"], verified=True)), flush=True)
        table = ("<!doctype html><meta charset='utf-8'>" +
                 html_table(("轮数", "原始预测漏字", "原始预测错字", "输出覆盖率",
                             "已输出字符准确率", "全部待预测字符准确率",
                             "锚点 B", "纠错 B", "归档 B", "推理 MB/s", "全文校验"), rows))
        (args.reports / "summary.html").write_text(table, encoding="utf-8")
        import swanlab

        if tracking is None:
            tracking = swanlab.init(project=args.project, workspace=args.workspace,
                                    experiment_name=args.name, mode="cloud",
                                    log_dir="work/logs/swanlab", config=dict(
                                        epochs=epochs, batch=args.batch, dtype="fp16",
                                        confidence=args.confidence, zstd_archive_bytes=result["zstd_archive_bytes"]))
        tracking.log({"results/逐轮归档与全文校验": swanlab.Html(table),
                      "restored/原文预测恢复对照": swanlab.Html(report.with_suffix(".html"))}, step=epoch)
    if tracking:
        tracking.finish()


if __name__ == "__main__":
    main()
