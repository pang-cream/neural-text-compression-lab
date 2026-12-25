"""Publish matched-epoch tables from multiple separator validation runs."""
import argparse
import json
from pathlib import Path
import time

from inference_report import html_table


def wait_for_results(reports, pid_dir, models, epoch):
    while True:
        ready = []
        for model in models:
            path = reports / model / f"epoch{epoch:04d}" / "result.json"
            try:
                result = json.loads(path.read_text(encoding="utf-8"))
            except (FileNotFoundError, json.JSONDecodeError):
                pid = int((pid_dir / f"{model}.pid").read_text())
                try:
                    state = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[-1].split()[0]
                except FileNotFoundError:
                    state = "Z"
                if state == "Z":
                    try:
                        result = json.loads(path.read_text(encoding="utf-8"))
                    except (FileNotFoundError, json.JSONDecodeError) as error:
                        raise RuntimeError(f"{model} validation exited without epoch {epoch}") from error
                else:
                    continue
            if result["epochs"] != epoch or not result["verification"]["verified"]:
                raise ValueError(f"Invalid validation result for {model} at epoch {epoch}")
            ready.append((model, result))
        if len(ready) == len(models):
            source_hashes = {result["source_sha256"] for _, result in ready}
            restored_hashes = {result["verification"]["sha256"] for _, result in ready}
            if len(source_hashes) != 1 or len(restored_hashes) != 1:
                raise ValueError(f"Corpora differ at epoch {epoch}")
            return ready
        time.sleep(10)


def report_html(models, epoch):
    rows = []
    for name, result in models:
        all_output, deployed, _ = result["results"]
        body = result["groups"]["body"][0]["masked_acc"]
        encode = result["encode"]
        rows.append((name, f'{result["params"]:,}', f'{all_output["masked_acc"]:.2%}', f"{body:.2%}",
                     f'{deployed["coverage"]:.2%}', f'{deployed["emitted_acc"]:.2%}',
                     f'{deployed["masked_acc"]:.2%}', f'{encode["weight_bytes"]:,}',
                     f'{encode["correction_bytes"]:,}', f'{result["sidecar_bytes"]:,}',
                     f'{result["archive_bytes"]:,}', f'{result["decode"]["inference_MB_s"]:.2f}',
                     f'{result["restore_MB_s"]:.2f}', "逐字节通过"))
    headers = ("模型", "参数量", "全输出命中率", "正文命中率", "0.10 覆盖率", "0.10 已输出准确率",
               "0.10 全部命中率", "权重 B", "纠错 B", "分隔符侧流 B", "归档 B", "推理 MB/s",
               "完整恢复 MB/s", "全文校验")
    return ("<!doctype html><meta charset='utf-8'><title>架构全文重建对照</title>"
            "<style>body{font:14px system-ui;margin:16px}table{border-collapse:collapse;width:100%}"
            "th,td{padding:8px;border-bottom:1px solid #ccc;text-align:right;white-space:nowrap}"
            "th{background:#edf1f7}th:first-child,td:first-child{text-align:left}</style>"
            f"<h2>同语料架构对照　第 {epoch} 轮</h2>"
            "<p>固定 FP16 和解码 batch 512。推理按归并文本计，完整恢复按原文计。</p>"
            + html_table(headers, rows))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reports", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--pid-dir", type=Path, required=True)
    parser.add_argument("--models", nargs="+", required=True)
    parser.add_argument("--epochs", type=int, nargs="+", required=True)
    parser.add_argument("--workspace", required=True)
    parser.add_argument("--project", required=True)
    parser.add_argument("--name", required=True)
    args = parser.parse_args()
    if min(args.epochs) < 1:
        parser.error("epochs must be positive")
    output_dir = args.output_dir or args.reports
    output_dir.mkdir(parents=True, exist_ok=True)
    import swanlab

    run = swanlab.init(project=args.project, workspace=args.workspace, experiment_name=args.name,
                       mode="cloud", log_dir="work/logs/swanlab",
                       config=dict(models=args.models, epochs=args.epochs))
    try:
        for epoch in sorted(set(args.epochs)):
            models = wait_for_results(args.reports, args.pid_dir, args.models, epoch)
            html = report_html(models, epoch)
            output = output_dir / f"epoch{epoch:04d}.html"
            output.write_text(html, encoding="utf-8")
            (output_dir / "summary.html").write_text(html, encoding="utf-8")
            run.log({"results/架构全文重建对照": swanlab.Html(output)}, step=epoch)
            print(f"Published {output}", flush=True)
    finally:
        run.finish()


if __name__ == "__main__":
    main()
