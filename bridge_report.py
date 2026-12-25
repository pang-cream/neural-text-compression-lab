"""Collect verified bridge benchmarks into static tables and optional SwanLab media."""
import argparse
import csv
import json
from pathlib import Path

from bridge_bench import summary_html, training_totals, online_parameters, peak_memory
from dense.stats import adaptive_slots


def record(name, result):
    packed, decoded = result["encode"], result["decode"]
    status = result["verification"]
    if (not status["verified"] or not result["trials"] or packed["source_sha256"] != status["sha256"]
            or decoded["sha256"] != status["sha256"]
            or status["bytes"] != packed["source_bytes"]
            or any(row["sha256"] != status["sha256"]
                   or row["bytes"] != status["bytes"]
                   or (packed.get("spelling") and row.get("spelling")!=packed["spelling"])
                   or row.get("online_hits")!=packed.get("online_hits")
                   or row.get("peer_hits")!=packed.get("peer_hits")
                   or row.get("tree_hits")!=packed.get("tree_hits")
                   or (packed.get("branch_quality") and row.get("branch_quality")!=packed["branch_quality"])
                   or row.get("prediction_sha256") != packed.get("prediction_sha256")
                   or row.get("correct") != packed.get("correct") for row in result["trials"])):
        raise ValueError(f"Incomplete verification for {name}")
    train = packed.get("train", {})
    speed = epochs = peak = None
    if train:
        epochs, speed, peak = training_totals(train)
    row = dict(name=name, mode=packed["mode"], targets=packed.get("targets"),
               accuracy=packed.get("accuracy"), body=packed.get("body_accuracy"),
               odd_accuracy=packed.get("odd_positions", packed).get("accuracy"),
               params=train.get("params"), train_MB_s=speed, train_MiB=peak, epochs=epochs,
               weight_format=packed["spec"].get("precision"),
               source_bytes=packed["source_bytes"], total_bytes=packed["archive_bytes"],
               ratio=packed["ratio"], encode_MB_s=packed["MB_s"],
               inference_MB_s=result.get("inference_MB_s"), decode_MB_s=result["decode_MB_s"],
               process_MB_s=result["process_decode_MB_s"], inference_MiB=peak_memory(decoded),
               repeats=len(result["trials"]), files=status["files"], sha256=status["sha256"])
    aux = packed.get("stream_train", {})
    row["stream_params"] = aux.get("params")
    row["online_params"] = online_parameters(packed) or None
    for slot, number in adaptive_slots(packed).items():
        row["adaptive_" + slot + "_slots"] = number
    row["weight_plan"] = (json.dumps(packed["spec"]["weight_plan"],sort_keys=True)
                          if "weight_plan" in packed["spec"] else None)
    row["all_params"] = (train.get("params", 0) + aux.get("params", 0) + online_parameters(packed)) or None
    row["encode_MiB"] = peak_memory(packed)
    row["encode_tree_rss_MiB"]=packed.get("process_tree_rss_peak_MiB")
    row["decode_tree_rss_MiB"]=decoded.get("process_tree_rss_peak_MiB")
    row["online_accuracy"] = packed.get("online_acc")
    info=packed["spec"].get("adaptive",{})
    row["online_profile"]=info.get("profile")
    row["peer_profile"]=info.get("peer",{}).get("profile")
    row["primary_percent"]=info.get("peer",{}).get("primary_percent")
    row["peer_accuracy"]=(packed["peer_hits"]/packed["online_tokens"] if "peer_hits" in packed else None)
    row["third_accuracy"]=(packed["tree_hits"]/packed["online_tokens"] if "tree_hits" in packed else None)
    row["third_profile"]=info.get("stack",{}).get("profile")
    row["tree_policy"]=info.get("stack",{}).get("policy")
    row["article_order"]=packed["spec"].get("article_order","pair" if packed["segments"].get("order") else None)
    row["lexical_mlp_width"]=info.get("stack",{}).get("mlp")
    row["tree_predictions"]=json.dumps(packed["branch_quality"]) if "branch_quality" in packed else None
    row["extra_policies"]=",".join(info.get("stack",{}).get("extra_policies",[]))
    row["tree_count"]=2+len(info["stack"].get("extra_policies",[])) if "stack" in info else None
    row["mixer"]=info.get("mixer")
    row["online_new_tokens_s"]=(packed["online_tokens"]/packed["online_seconds"]
                                if packed.get("online_tokens") and packed.get("online_seconds") else None)
    row["form_split_percent"]=packed.get("form_split_percent")
    row["decoder_manifest_sha256"]=decoded.get("decoder_manifest_sha256")
    spelling = decoded.get("spelling",{})
    for k in ("accuracy","ambiguous_accuracy","body_accuracy","errors","ambiguous","majority_errors",
              "before_pairs_errors","before_pairs_accuracy","pair_count","pair_bytes","mask_bytes",
              "both_count","determined_positions","pair_errors"):
        row["spelling_"+k] = spelling.get(k)
    row["online_encode_seconds"] = packed.get("online_seconds")
    row["online_decode_seconds"] = decoded.get("online_seconds")
    row["online_MiB"] = decoded.get("online_peak_MiB")
    row["pipeline_seconds"] = packed.get("pipeline_seconds")
    row["pipeline_MB_s"] = packed.get("pipeline_MB_s")
    row["pipeline_estimated_start"] = packed.get("pipeline_estimated_start")
    row["online_details"] = json.dumps(packed.get("online_models"),sort_keys=True) if "online_models" in packed else None
    row["form_version"] = packed["spec"].get("form_version")
    row["total_bits_per_character"] = 8*row["total_bytes"]/packed["tokens"] if packed.get("tokens") else None
    row["above_5MB_B"] = row["total_bytes"] - 5_000_000
    row["stream_precision"] = packed["spec"].get("stream_precision")
    row["compute"] = packed["spec"].get("compute", "fp16") if train else None
    row["refine_seconds"] = train.get("refinement", {}).get("seconds")
    row["errors"] = packed.get("errors")
    row["body_errors"] = packed.get("body_errors")
    row["correction"] = packed["spec"].get("correction", "bitmap") if "targets" in packed else None
    row["batch"] = packed["spec"].get("batch")
    row["payload"] = packed["spec"].get("payload_codec", "zstd")
    row["stream_bits_per_char"] = packed.get("stream_bits_per_token")
    row["stream_epochs"], row["stream_train_MB_s"], row["stream_train_MiB"] = (
        training_totals(aux) if aux else (None, None, None))
    for segment in ("weights", "stream_weights", "anchors", "anchor_high", "hints", "table", "joint", "edits", "raw", "tokens",
                    "dictionary", "separators", "vocab", "variants", "style", "order", "phrases", "hint_map",
                    "tree_map","lane_starts","manifest", "header"):
        row[segment + "_B"] = packed["segments"].get(segment, 0)
    if sum(value for key, value in row.items() if key.endswith("_B") and key != "above_5MB_B") != row["total_bytes"]:
        raise ValueError(f"Segments do not add up for {name}")
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reports", nargs="+", type=Path)
    parser.add_argument("--output", type=Path, required=True, help="summary .html, plus .csv alongside")
    parser.add_argument("--publish", action="store_true")
    parser.add_argument("--samples", nargs="+", default=[], help="report stems to attach to the overview")
    parser.add_argument("--project", default="Interesting")
    parser.add_argument("--workspace", default="pang_cream")
    parser.add_argument("--run-id")
    parser.add_argument("--step", type=int, default=1)
    args = parser.parse_args()
    if args.output.suffix != ".html" or any(p.suffix != ".json" for p in args.reports):
        parser.error("Choose .json inputs and .html output")
    sources = {p.stem: p for p in args.reports}
    if len(sources) != len(args.reports) or any(n not in sources for n in args.samples):
        parser.error("Select unique report stems and include every requested sample")
    protected = [p.with_suffix(ext).resolve() for p in sources.values()
                 for ext in (".html", ".samples.html")]
    if args.output.resolve() in protected:
        parser.error("Do not replace an individual result")
    results = [(name, json.loads(path.read_text(encoding="utf-8"))) for name, path in sources.items()]
    rows = [record(name, result) for name, result in results]
    targets = {(row["sha256"], row["files"], obj["encode"]["spec"].get("normalized_target", False))
               for row, (_, obj) in zip(rows, results, strict=True)}
    if len(targets) != 1:
        parser.error("All inputs must cover the same target corpus and representation")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(summary_html(results), encoding="utf-8")
    with args.output.with_suffix(".csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"{len(results)} verified configurations in {args.output}", flush=True)
    if args.publish:
        import swanlab

        samples = {name: sources[name].with_suffix(".samples.html") for name in args.samples}
        if any(not path.exists() for path in samples.values()):
            parser.error("A selected result does not contain a prediction preview")
        run = swanlab.init(project=args.project, workspace=args.workspace, id=args.run_id,
                           resume="must" if args.run_id else None, mode="cloud",
                           experiment_name=None if args.run_id else args.output.stem,
                           log_dir="work/logs/swanlab")
        media = {"results/全文命中率和归档对照": swanlab.Html(args.output)}
        for name, path in samples.items():
            media[f"restored/{name}"] = swanlab.Html(path)
        run.log(media, step=args.step)
        run.finish()


if __name__ == "__main__":
    main()
