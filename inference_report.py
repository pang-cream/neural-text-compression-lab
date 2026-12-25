"""Write an inference results table and optionally attach it to SwanLab."""
import argparse
import csv
from html import escape
import json
from pathlib import Path

COLUMNS = ("隐藏维度", "参数量", "部署精度", "batch / 块", "GPU MB/s", "到主机 MB/s",
           "权重 MiB", "GPU 峰值 MiB", "预测准确率")


def rows_for(reports):
    for report in sorted(reports, key=lambda item: item["config"]["hidden"]):
        hidden = report["config"]["hidden"]
        for row in report["results"]:
            yield (hidden, row["params"], row["precision"].upper(), row["batch"],
                   f'{row["gpu_MB_s"]:.2f}', f'{row["host_MB_s"]:.2f}',
                   f'{row["weight_bytes"] / 2**20:.3f}', f'{row["peak_gpu_MiB"]:.1f}',
                   f'{row["byte_acc"]:.2%}')


def html_table(columns, rows):
    cells = "".join(f"<th>{escape(title)}</th>" for title in columns)
    body = "".join("<tr>" + "".join(f"<td>{escape(str(value))}</td>" for value in row) + "</tr>"
                   for row in rows)
    return f"<table><thead><tr>{cells}</tr></thead><tbody>{body}</tbody></table>"


def preview_html(samples, label=""):
    rows = []
    for index, item in enumerate(samples, 1):
        filename = item["path"]
        location = f"{index}. {filename} · 字节偏移 {item.get('offset', 0)}"
        raw = item.get("predicted", "—")
        if "raw_matches" in item:
            raw += (f"\n\n本段命中 {item['raw_matches']}/{item['length']} 字节"
                    f"\n原文前 16 B  {item['original_hex']}"
                    f"\n预测前 16 B  {item['predicted_hex']}")
        rows.append((location, item["original"], raw, item["restored"]))
    table = html_table(("位置", "原文", "模型直接预测", "纠错后恢复"), rows)
    return f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<title>原文、模型预测和恢复</title>
<style>
body {{ font: 14px system-ui, sans-serif; margin: 16px; color: #172235; background: #fff; }}
table {{ border-collapse: collapse; width: 100%; table-layout: fixed; }}
th, td {{ padding: 10px; border-bottom: 1px solid #d6dbe5; text-align: left; vertical-align: top;
           white-space: pre-wrap; overflow-wrap: anywhere; }}
th {{ background: #edf1f7; }}
th:first-child {{ width: 13%; }}
tr:nth-child(even) {{ background: #f8fafc; }}
</style><body><h2>{len(rows)} 条原文／模型预测／纠错恢复</h2>
<p>{escape(label)} 恢复文本来自通过全文逐字节校验的输出。</p>{table}
</body></html>"""


def write_html(output, reports, validations):
    source = reports[0]["config"]
    verification = []
    for data in validations:
        mode = data["sample_mode"]
        run = data["runs"][mode]
        verification.append((data["hidden"], data["dtype"].upper(), data["batch"], run["files_verified"],
                             f'{run["restored_byte_acc"]:.0%}', f'{run["archive_bytes"]:,}',
                             f'{run["decode_MB_s"]:.2f}'))
    checked = (html_table(("隐藏维度", "部署精度", "batch / 块", "校验文件数", "恢复准确率",
                           "归档字节", "完整解码 MB/s"), verification) if verification else "")
    output.write_text(f"""<!doctype html>
<html lang="zh-CN"><meta charset="utf-8"><title>BiLSTM 推理配置对照</title>
<style>
body {{ margin: 20px; color: #172235; background: #fff; font: 14px system-ui, sans-serif; }}
table {{ border-collapse: collapse; width: 100%; font-variant-numeric: tabular-nums; }}
th, td {{ padding: 6px 10px; text-align: right; border-bottom: 1px solid #d6dbe5; white-space: nowrap; }}
th {{ background: #edf1f7; text-align: right; }}
tr:nth-child(even) {{ background: #f8fafc; }}
</style><body>
<h2>BiLSTM 推理配置对照</h2>
<p>{escape(source["gpu"])} · {source["bytes"]:,} 字节 · 每组 {source["passes"]} 次完整推理取中位数</p>
<p>到主机吞吐计入回传。预测准确率按纠错前的字节计算。W8A16 表示以 INT8 保存权重、以 FP16 执行计算。</p>
{html_table(COLUMNS, rows_for(reports))}
{checked}
</body></html>""", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("matrices", type=Path, nargs="+")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--validation", type=Path, nargs="*", default=[])
    parser.add_argument("--csv", type=Path)
    parser.add_argument("--publish", action="store_true")
    parser.add_argument("--workspace")
    parser.add_argument("--project", default="bilstm-byte-codec")
    parser.add_argument("--name", default="BiLSTM 推理配置对照")
    parser.add_argument("--run-id", help="add the table and verified samples to an existing run")
    parser.add_argument("--publish-step", type=int, help="SwanLab step for an updated table")
    args = parser.parse_args()
    if args.run_id and (not args.publish or len(args.matrices) != 1):
        parser.error("--run-id requires --publish and exactly one matrix")
    reports = [json.loads(path.read_text(encoding="utf-8")) for path in args.matrices]
    schema = reports[0]["config"]
    hidden_sizes = set()
    by_params = {}
    for report in reports:
        config = report["config"]
        if config["input_sha256"] != schema["input_sha256"]:
            parser.error("the matrices must refer to the same corpus")
        observed = {(row["precision"], row["batch"]) for row in report["results"]}
        expected = {(precision, batch) for precision in config["precisions"] for batch in config["batches"]}
        if observed != expected or len(observed) != len(report["results"]):
            parser.error(f"matrix H{config['hidden']} is incomplete")
        hidden_sizes.add(config["hidden"])
        by_params[report["results"][0]["params"]] = config["hidden"]
    validations = []
    for path in args.validation:
        entry = json.loads(path.read_text(encoding="utf-8"))
        run = entry["runs"].get(entry.get("sample_mode"), {})
        if (not run.get("verified") or run.get("sha256") != schema["input_sha256"]
                or run.get("params") not in by_params or not entry.get("samples")
                or any(row["original"] != row["restored"] for row in entry["samples"])):
            parser.error(f"missing validated samples or matching checkpoint in {path}")
        entry["hidden"] = by_params[run["params"]]
        validations.append(entry)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_html(args.output, reports, validations)
    if args.csv:
        with args.csv.open("w", encoding="utf-8-sig", newline="") as data:
            writer = csv.writer(data)
            writer.writerow(COLUMNS)
            writer.writerows(rows_for(reports))
    if args.publish:
        import swanlab

        config = dict(gpu=schema["gpu"], source_bytes=schema["bytes"],
                      hidden_sizes=sorted(hidden_sizes), batches=schema["batches"],
                      precisions=schema["precisions"], measured_configurations=sum(len(d["results"])
                                                                                   for d in reports))
        tracking = swanlab.init(project=args.project, workspace=args.workspace,
                                experiment_name=args.name if not args.run_id else None,
                                id=args.run_id, resume="must" if args.run_id else None,
                                log_dir="work/logs/swanlab", mode="cloud",
                                config=config if not args.run_id else None)
        media = {"results/配置对照表": swanlab.Html(args.output, caption="GPU 推理吞吐与权重对照")}
        for entry in validations:
            label = f"H{entry['hidden']} {entry['dtype'].upper()} batch {entry['batch']}"
            media[f"restored/H{entry['hidden']}_原文预测恢复"] = swanlab.Html(
                preview_html(entry["samples"], label), caption=label)
        step = args.publish_step if args.publish_step is not None else (
            max(schema["batches"]) + 1 if args.run_id else 1)
        tracking.log(media, step=step)
        tracking.finish()


if __name__ == "__main__":
    main()
