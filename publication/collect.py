"""Build the offline, auditable data tables used by the article. Run at the project root."""
import argparse
import csv
from hashlib import sha256
import json
import math
from pathlib import Path
import re
import shutil

from bridge_report import record
from dense.snapshot import digest

RAW = "80607927f23e6a242d7f58274994106a3644fa5063f8722338b3f5f3187f2947"
TARGET = "2d12ba1a3b66309595fbec26ab711be839a2a627c6ebffb150caa8d4efef98fe"
RAW_BYTES, SIZE, CHARS, GOAL = 108968229, 99716595, 39630696, 5000000
RUNS = "https://swanlab.cn/@pang_cream/Interesting/runs/"
BASE = "r2-zstd-22"
OLD = "radix12-m30-forms0"
FIXED = "residue11-cost-radix30"
FAST = "dual11-s100-wide-cache"
EXACT = "exact24-anchors40-v2"
SINGLE = "r2-single-replay6-score"
TRIPLE = "r2-triple-stack"
DOUBLE = "r2-stack-lstm12-m29"
SIX = "r2-grove-lstm12-m28"
LSTM = "r2-lstm12-m29"
SHIP = (BASE, OLD, FIXED, FAST, EXACT, LSTM, DOUBLE, SIX, SINGLE)
PROFILES = {"r2-han4096-wide14": "m4ao69o1", "r2-han4096-replay6": "fxfptooc",
            "r2-skip4096-replay12": "9ooj3dr7"}
LINKS = {TRIPLE: "m4ao69o1", SINGLE: "fxfptooc", EXACT: "z991ltah",
         FIXED: "kfvzlax6", FAST: "y86f208r", OLD: "mk0lwemx", **PROFILES}
LABELS = {
    BASE: "zstd 22", OLD: "上一轮 CPU", FIXED: "混合量化 BiLSTM",
    FAST: "INT6 BiLSTM + GRU", EXACT: "24 个双向 GRU 专家",
    "r2-lex12-m29": "CPU 词向量", "r2-gate12-m30": "CPU 门控递归",
    "r2-cache12-skip": "CPU 局部缓存", "r2-blend12-skip": "CPU 混合概率",
    "r2-cont12-m29": "CPU 上下文延续", "r2-fields12-m28": "CPU 字符类别",
    "r2-score12-m27": "CPU 可靠性估计", LSTM: "CPU 单词表 LSTM",
    DOUBLE: "CPU 双词表 LSTM", SIX: "CPU 六词表 LSTM",
    SINGLE: "单卡 Transformer",
}
MODEL_NAMES = {"bilstm-h128-l3": "BiLSTM", "conv-h224-l6": "扩张卷积", "mlp-h352-l3": "残差 MLP",
               "transformer-h160-l4": "Transformer", "transformer-h160-l4-conditional": "条件头 Transformer"}
CPU_KEYS = ("mixer", "lexical", "recurrent", "spelling", "quotient")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def tab(path, rows):
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def move_copy(src, dest):
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not dest.exists() or digest(src) != digest(dest):
        shutil.copyfile(src, dest)


def verification(row, orig=True):
    v = row["verification"]
    require(v.get("verified") and v["sha256"] == (RAW if orig else TARGET)
            and v["files"] == (11693 if orig else 1) and v["bytes"] == (RAW_BYTES if orig else SIZE),
            "Result does not cover the expected entire corpus")


def history(root, out):
    """Keep original-directory, normalized-plus-sidecar and single-file metrics separate."""
    reports, tables = out/"reports/history", out/"statistics"
    def checked(path):
        file = root / path
        move_copy(file, reports / path)
        return read(file)
    byte_rows = []
    choices = [("roundtrip/large-final-d2048.json","zstd","zstd 3",None,None),
               ("roundtrip/large-final-d4096.json","xor","BiLSTM H32",6000,None)]
    choices.extend((f"overfit/step{n}.json","xor","BiLSTM H256",n,None) for n in (6000,20000,60000))
    choices.extend((f"overfit-1000/epoch{n:04d}.json","xor","BiLSTM H256 长训",None,n)
                   for n in (1,10,50,100))
    for path, method, name, steps, epoch in choices:
        data = checked(path)
        j = data["runs"][method]
        require(j["verified"] and j["sha256"] == RAW and j["source_bytes"] == RAW_BYTES
                and j["archive_bytes"] == j["weight_bytes"]+j["payload_bytes"]+j["metadata_bytes"], path)
        byte_rows.append(dict(model=name, steps=steps, epoch=epoch, batch=data["batch"],
            parameters=j["params"], raw_bytes=RAW_BYTES, wrong=j["wrong_bytes"], byte_acc=j.get("byte_acc"),
            weight_bytes=j["weight_bytes"], stream_bytes=j["payload_bytes"], header_bytes=j["metadata_bytes"],
            archive_bytes=j["archive_bytes"], encode_MB_s=j["encode_MB_s"], decode_MB_s=j["decode_MB_s"],
            decode_MiB=j.get("decode_peak_gpu_MiB"), sha256=RAW, report=path))
    tab(tables/"byte-experiments.csv", byte_rows)
    speeds = []
    for hidden in (32,128,256,512):
        j = checked(f"inference/h{hidden}.matrix.json")
        require(j["config"]["input_sha256"] == RAW and j["config"]["passes"] == 3, hidden)
        for m in j["results"]:
            speeds.append(dict(hidden=hidden, **{k:m[k] for k in ("precision","batch","params","weight_bytes",
                "gpu_MB_s","host_MB_s","peak_gpu_MiB","wrong_bytes")},byte_acc=1-m["wrong_bytes"]/RAW_BYTES))
    require(len(speeds) == 48, "Unexpected inference sweep")
    tab(tables/"inference.csv", speeds)
    rows = []
    paths = sorted(root.glob("context/epoch*.json")) + sorted(root.glob("capacity/*/epoch*.json"))
    for p in paths:
        path = p.relative_to(root)
        j = checked(path)
        verification(j)
        e, d = j["encode"], j["decode"]
        n, emitted, hit = e["masked_count"], e["masked_count"]-e["missing_chars"], e["matched_masked_chars"]
        require(d["sha256"] == RAW and n == 20689494 and emitted-hit == e["substituted_chars"], p)
        key = "h64-l1-bi" if path.parts[0] == "context" else p.parent.name
        rows.append(dict(model=key, epoch=int(p.stem[5:]), targets=n, matched=hit, missing=n-emitted,
                         replacements=emitted-hit, coverage=emitted/n, emitted_acc=hit/emitted if emitted else None,
                         all_acc=hit/n, weight_bytes=e["weight_bytes"], edit_bytes=e["correction_bytes"],
                         archive_bytes=e["archive_bytes"], inference_MB_s=d["inference_MB_s"],
                         decode_MB_s=d["decode_MB_s"], report=path.as_posix()))
    tab(tables/"character-anchors.csv", rows)
    for area in ("capacity","architecture"):
        move_copy(root/area/"summary.csv",tables/f"{area}-summary.csv")
    paired = []
    for epoch,name in ((25,"paired-epoch0025"),(50,"paired-accuracy")):
        result = checked(f"architecture/separators/{name}.json")
        for x in result["runs"]:
            a, b = x["raw"], x["normalized"]
            left, right = a["common_body"], b["common_body"]
            require(left["targets"] == right["targets"], "Paired positions differ")
            paired.append(dict(epoch=epoch, threshold=x["confidence"], positions=left["targets"],
                               raw_all=a["all"]["accuracy"], normalized_all=b["all"]["accuracy"],
                               raw_paired=left["accuracy"], normalized_paired=right["accuracy"],
                               delta_pp=(right["accuracy"]-left["accuracy"])*100))
    tab(tables/"separator-pairs.csv",paired)
    conf = checked("small-batch/baseline-and-b64-e1.json")["models"][0]
    require(conf["source_sha256"]==TARGET and conf["epochs"]==50 and conf["params"]==646511,
            "Confidence sweep must use the paired model")
    thresholds = []
    for group,points in {"all":conf["results"],**conf["groups"]}.items():
        for x in points:
            n,m,h=x["masked"],x["emitted"],x["matched"]
            require(0<h<=m<=n and x["coverage"]==m/n and x["emitted_acc"]==h/m
                    and x["masked_acc"]==h/n, "Incorrect confidence accounting")
            thresholds.append(dict(group=group,threshold=x["confidence"],targets=n,
                emitted=m,matched=h,coverage=m/n,emitted_acc=h/m,all_acc=h/n))
    require(len(thresholds)==24 and thresholds[0]["targets"]==CHARS//2, "Incomplete threshold scan")
    tab(tables/"thresholds.csv",thresholds)
    rows = []
    for area in ("parallel-models","small-batch"):
        for p in sorted(root.glob(f"{area}/*/epoch*/result.json")):
            path = p.relative_to(root)
            j = checked(path)
            verification(j)
            label = path.parts[1]
            base, filtered = (next(r for r in j["results"] if r["confidence"] == v) for v in (0., .1))
            body = next(r for r in j["groups"]["body"] if r["confidence"] == 0)
            require(j["source_sha256"] == j["decode"]["sha256"] == TARGET
                    and j["archive_bytes"] == j["sidecar_bytes"] + j["encode"]["archive_bytes"]
                    and filtered["matched"] == j["encode"]["matched_masked_chars"]
                    and filtered["masked"] == base["masked"] == CHARS//2, path)
            rows.append(dict(group=area, model=MODEL_NAMES.get(label, "Transformer"),
                batch=512 if area == "parallel-models" else int(label[1:]), epoch=j["epochs"], params=j["params"],
                full_acc=base["masked_acc"], body_acc=body["masked_acc"], coverage=filtered["coverage"],
                emitted_acc=filtered["emitted_acc"], all_acc=filtered["masked_acc"], sidecar_bytes=j["sidecar_bytes"],
                archive_bytes=j["archive_bytes"], inference_MB_s=j["decode"]["inference_MB_s"],
                restore_MB_s=j["restore_MB_s"],report=path.as_posix()))
    tab(tables/"architectures.csv", rows)
    return dict(byte=len(byte_rows), inference=len(speeds), character=len(paths), architectures=len(rows),
                thresholds=len(thresholds),paired=len(paired))


def audit_training(results, source, out):
    curves, summaries = [], {}
    for f in sorted((source / "training").glob("r2-*.json")):
        if f.stem not in results and f.stem not in PROFILES:
            continue
        data = read(f)
        require(data["source_sha256"] == TARGET, f)
        is_gpu = f.stem in PROFILES
        points = data["rows"]
        symbols = data["new_symbols" if is_gpu else "symbols"]
        loss = sum(r["count"]*r["loss"] for r in points)/symbols
        acc = sum(r["count"]*r["acc"] for r in points)/symbols
        require(math.isclose(acc, data["acc"], abs_tol=1e-8) and math.isclose(loss, data["loss"], abs_tol=1e-7)
                and points[-1]["end"] == sum(r["count"] for r in points) == symbols, f)
        if not is_gpu:
            require(data["bytes"] == results[f.stem]["total_bytes"] and
                    data["archive_sha256"] == results[f.stem]["archive_sha256"], f)
        record_type = "Transformer top-1" if is_gpu else "CPU 首套词表逐位贪心"
        for idx, point in enumerate(points):
            curves.append(dict(name=f.stem, method=record_type, index=idx+1, symbols=point["end"],
               count=point["count"], accuracy=point["acc"], loss=point["loss"], estimated=data.get("estimated",False),
               replay=point.get("replay_symbols"), replay_sample_loss=point.get("replay_sample_loss"),
               replay_sample_symbols=point.get("replay_sample_symbols"), train_step=point.get("train_step")))
        summaries[f.stem] = dict(name=f.stem, method=record_type, n=symbols, hits=data["hits"],
            acc=data["acc"], loss=data["loss"], estimated=data.get("estimated",False),
            seconds=data["seconds"], MB_s=data.get("encoding_MB_s",data.get("training_MB_s")),
            symbols_s=symbols/data["seconds"], params=data.get("params"), gpu=data.get("gpu"),
            peak_MiB=data.get("peak_MiB"), replay=data.get("replay_symbols"),
            total_symbols_s=data.get("including_replay_per_s"), samples=len(points))
        for item in (f, f.with_suffix(".html")):
            if item.is_file():
                move_copy(item, out/"reports/training"/item.name)
    tab(out/"statistics/online-curves.csv", curves)
    tab(out/"statistics/online-summary.csv", list(summaries.values()))
    return summaries


def checked_links(diagnostics, out, used):
    links = {}
    times=read(diagnostics/"time-index.json") if (diagnostics/"time-index.json").exists() else {}
    citations=set()
    for doc in Path(".").glob("*.md"):
        citations.update(re.findall(re.escape(RUNS)+r"([a-z0-9]{8})\b",doc.read_text(encoding="utf-8")))
    for f in sorted(diagnostics.glob("cloud-*.json")):
        for r in read(f):
            require(r["url"] == RUNS+r["id"], r["id"])
            if r["state"] == "FINISHED":
                old = links.get(r["id"])
                if old:
                    require(old["name"] == r["name"], "SwanLab name changed")
                    if old["checked_utc"] > r["checked_utc"]:
                        r, old = old, r
                    if "compared" not in r and "compared" in old and r["series"]==old["series"]:
                        r = dict(r,compared=old["compared"])
                links[r["id"]] = r
    by_name = {r["name"]:r["id"] for r in links.values()}
    ids = {**LINKS,**by_name}
    for name in (TRIPLE, SINGLE, EXACT):
        ids[name] = LINKS[name]
    for key in list(links):
        if links[key]["name"] not in used and key not in citations | set(ids.get(k) for k in used) | {
            "2jncofjz","38phmdm0","mx0rzmnj","yf9444uz","4qlr4t5p","gefch10l","sjfvls4p","k87spbrj",
            "fqhbv5kx","bqgcslyi","ygltzu8s","9hylutvr","ypz423sw","qdqax36l","9arvc26l","0pff4hr4",
            "82vpfcie","fcqwkrww","0sbhxsl3","0gdi15bj","lmaou8m6","cq627kmv","mk0lwemx","z991ltah"}:
            del links[key]
        elif key in times:
            t=times[key]
            require(t["name"]==links[key]["name"], "Record name mismatch")
            links[key].update(created_cn=t["created_cn"],created_utc=t["created_utc"])
        proof=diagnostics/f"coding-{key}.json"
        if key in links and key in PROFILES.values() and proof.is_file():
            data=read(proof)
            require(data["name"]==links[key]["name"] and data["id"]==key,"Coding report mismatch")
            links[key].update(coding=data["metrics"],coding_checked_utc=data["checked"])
    stats = [dict(name=r["name"],id=key,url=r["url"],state=r["state"],created_cn=r.get("created_cn"),
                  train_loss=r["series"].get("train/loss"),train_acc=r["series"].get("train/acc"),
                  replay_loss=r["series"].get("train/replay_loss"),
                  checked_points=sum(x["n"] for x in r.get("compared",{}).values()) or None,
                  code_points=sum(x["matched_steps"] for x in r.get("coding",{}).values()) or None,
                  legacy=" | ".join(f"{k} ({n})" for k,n in r["series"].items() if not k.startswith("train/")),
                  media=" | ".join(r["media"]),
                  checked_utc=r["checked_utc"]) for key,r in sorted(links.items(),key=lambda a:a[1].get("created_utc",""))]
    tab(out/"statistics/swanlab.csv",stats)
    (out/"reports/swanlab.json").write_text(json.dumps(list(links.values()),ensure_ascii=False,indent=2)+"\n")
    return {key:RUNS+rid for key,rid in ids.items() if rid in links}


def process_peaks(work, name, data, strict):
    """GNU time measures the largest single process. Never add it to tree RSS."""
    if not name.startswith("r2-") or name==BASE:
        return {}
    log=work/"logs/benchmark/dense"/(name+".log")
    if not log.exists() and not strict:
        return {}
    text=log.read_text(errors="replace")
    matches=[json.loads(s) for s in text.splitlines() if s.startswith('{"name":')]
    stages={}
    for chunk in text.split("Command being timed: ")[1:]:
        first=chunk.splitlines()[0]
        if "bridge_bench.py" not in first or name+".brg" not in first or "Exit status: 0" not in chunk:
            continue
        kind="encode" if "--encode-only" in first else "decode" if "--resume-encoding" in first else None
        m=re.search(r"Maximum resident set size \(kbytes\): (\d+)",chunk)
        if m and kind:
            stages[kind+"_single_process_MiB"]=int(m[1])/1024
    if not strict and not matches:
        return {}
    require(len(stages)==2 and matches and matches[-1]["name"]==name and
            matches[-1]["verified"]==data["verification"] and
            matches[-1]["archive"]==data["encode"]["archive_bytes"], f"Unmatched timing report: {name}")
    return stages


def normalized(work, out, strict):
    from dense.size_report import bind_decoder

    source = work/"reports/normalized"
    main = (work/"data/wiki30m-normalized/wiki30m.txt").read_bytes()
    require(len(main) == SIZE and sha256(main).hexdigest() == TARGET, "Not the article's normalized target")
    raw = main.decode("utf-8")
    require(len(raw) == CHARS, "Unexpected code point count")
    reports, tables = out/"reports/normalized", out/"statistics"
    all_results, sample_rows, groups, tree_details = {}, [], [], []
    for p in sorted(source.glob("*.json")):
        data = read(p)
        if not isinstance(data,dict) or "verification" not in data or "encode" not in data:
            continue
        name, enc, dec = p.stem, data["encode"], data["decode"]
        verification(data, orig=False)
        require(enc["spec"].get("normalized_target") and enc.get("tokens", CHARS)==CHARS, p)
        row = record(name,data)
        row["total_bits_per_character"] = 8*row["total_bytes"]/CHARS
        row["archive_sha256"] = enc.get("archive_sha256")
        row["wall_encode_MB_s"] = enc.get("pipeline_MB_s", enc["MB_s"])
        row["wall_seconds"] = enc.get("pipeline_seconds",enc["seconds"])
        row["decode_seconds"] = SIZE/row["decode_MB_s"]/1e6
        row["online_CPU_slots"] = sum(row["adaptive_"+k+"_slots"] for k in CPU_KEYS)
        row["stored_weights_B"] = row["weights_B"]+row["stream_weights_B"]
        row["temporary_bytes"] = (enc.get("tree_work_bytes",0)+enc.get("trace_work_bytes",0)) or None
        row["encode_single_process_MiB"]=row["decode_single_process_MiB"]=None
        if name in LABELS:
            row.update(process_peaks(work,name,data,strict))
            archive = work / f"archives/normalized/{name}.brg"
            if archive.is_file():
                from bridge_codec import load_archive
                spec, parts = load_archive(archive)
                sizes = {k:len(v) for k,v in parts.items()}
                sizes["header"] = archive.stat().st_size-sum(sizes.values())
                h = digest(archive)
                require(sizes == enc["segments"] and spec == enc["spec"] and h == enc.get("archive_sha256",h), name)
                row["archive_sha256"] = h
        all_results[name] = row
        move_copy(p, reports / p.name)
        if name not in LABELS:
            continue
        for key, stats in enc.get("bit_budget",{}).get("groups",{}).items():
            groups.append(dict(name=name, group=key, **stats))
        for i, stats in enumerate(enc.get("branch_quality",[])):
            tree_details.append(dict(name=name, branch=i+1, **stats))
        if name == BASE:
            continue
        for suffix in (".html",".samples.html"):
            dest = p.with_suffix(suffix)
            if dest.exists():
                move_copy(dest,reports/dest.name)
        samples = dec.get("samples",[])
        require(len(samples) == 6, f"Unexpected sample count: {name}")
        for i,s in enumerate(samples):
            a, n = s["token_offset"], s["size"]
            original = raw[a:a+n].replace(chr(30),"〈分隔〉")
            require(original == s["restored"], f"Sample mismatch: {name}, {a}")
            alt = s.get("alternative_predictions",[])
            kind=s.get("preview") or ("给定低位" if name in (FIXED,FAST) else "给定锚点")
            sample_rows.append(dict(name=name, index=i+1, offset=a, chars=n, selection=s.get("selection"),
                preview={"form":"给定基础字的字形","online-base":"在线基础字"}.get(kind,kind),
                original=original, predicted=s["predicted"], peer=alt[0] if alt else None,
                third=alt[1] if len(alt)>1 else None, form_prediction=s.get("spelling"),
                before_pairs=s.get("before_pairs"), restored=s["restored"]))
    require(BASE in all_results and all_results[BASE]["total_bytes"]==32071340, "Wrong zstd baseline")
    train = audit_training(all_results,source,out)
    urls = checked_links(work/"reports/diagnostics/round2",out,set(all_results)|set(PROFILES)|{"round2-overview"})
    path_map = {DOUBLE: ("r2-stack-lstm-pilot01/cpu.tar.xz","cpu-dual.tar.xz"),
                SIX: ("r2-grove-final/cpu.tar.xz","cpu-six.tar.xz"),
                TRIPLE: ("r2-stack-lean-pilot/gpu.tar.xz","gpu-triple.tar.xz"),
                SINGLE: ("r2-single-pair01/gpu.tar.xz","gpu-single.tar.xz")}
    path_map[BASE] = path_map[DOUBLE]
    packages, selected = [], []
    if strict:
        require(set(LABELS).issubset(all_results), "Final report pending")
        require(set(PROFILES).issubset(train), "Training report pending")
        require(TRIPLE not in all_results and SINGLE in all_results, "Exclude unverified archives")
        require(all(r.get("created_cn") for r in read(out/"reports/swanlab.json")),"Read SwanLab creation times")
        for title in ("round2-overview","round2-size"):
            with (source/(title+".csv")).open(encoding="utf-8-sig",newline="") as f:
                mirror=list(csv.DictReader(f))
            require(len(mirror)==len(LABELS) and {row["name"] for row in mirror}==set(LABELS),title)
            for row in mirror:
                ref=all_results[row["name"]]
                require(row["sha256"]==TARGET and int(row["total_bytes"])==ref["total_bytes"] and
                        float(row["decode_MB_s"])==ref["decode_MB_s"], "Inconsistent overview: "+row["name"])
            for extension in (".csv",".html"):
                move_copy(source/(title+extension),out/"reports"/(title+extension))
    for name,r in sorted(all_results.items(), key=lambda item:item[1]["total_bytes"]):
        r["url"] = urls.get(name, urls.get("round2-overview") if name == BASE else None)
        if name not in LABELS:
            continue
        main = sum(r[k+"_B"] for k in ("tokens","raw","hints","anchors","anchor_high","joint","table"))
        aux = sum(r[k+"_B"] for k in ("variants","style","edits"))
        rest = r["total_bytes"]-main-aux-r["stored_weights_B"]
        require(rest >= r["header_B"] + r["manifest_B"], "Overlapping archive segments")
        if name in path_map and r.get("decoder_manifest_sha256"):
            file,dest = path_map[name]
            pkg = out / "runtime" / dest
            move_copy(work/"build/recheck"/file,pkg)
            item = dict(name=name, total_bytes=r["total_bytes"], source_bytes=SIZE,decoder_package=None,
                        decoder_manifest_sha256=r["decoder_manifest_sha256"], further_zstd=None)
            bind_decoder(item, pkg)
            packages.append(item)
        if strict:
            require((name==BASE or r["url"]) and r["archive_sha256"], f"Missing archive or URL: {name}")
            if name.startswith("r2-") and name!=BASE:
                require(name in train or r["online_params"], f"Missing training: {name}")
        if name in SHIP:
            archive=work/f"archives/normalized/{name}.brg"
            require(digest(archive)==r["archive_sha256"], name)
            move_copy(archive,out/"archives"/archive.name)
        selected.append(dict(name=name, label=LABELS[name], total_bytes=r["total_bytes"], ratio=r["total_bytes"]/SIZE,
            bpc=r["total_bits_per_character"], saved_zstd=1-r["total_bytes"]/all_results[BASE]["total_bytes"],
            remaining=r["above_5MB_B"], main=main, weights=r["stored_weights_B"], extra=aux, other=rest,
            wall_encode_MB_s=r["wall_encode_MB_s"], cumulative_encode_MB_s=r["encode_MB_s"],
            decode_MB_s=r["decode_MB_s"], startup_decode_MB_s=r["process_MB_s"], decode_s=r["decode_seconds"],
            repeats=r["repeats"], cpu_slots=r["online_CPU_slots"], neural_params=r.get("all_params") or 0,
            conditional_acc=r["accuracy"], form_acc=r["spelling_accuracy"], cpu_greedy=train.get(name,{}).get("acc"),
            tf_top1=r["online_accuracy"], peer_top1=r["peer_accuracy"], third_top1=r["third_accuracy"],
            gpu_max_MiB=r.get("online_MiB") or r.get("inference_MiB"), rss_MiB=r.get("decode_tree_rss_MiB"),
            encode_single_process_MiB=r.get("encode_single_process_MiB"),
            decode_single_process_MiB=r.get("decode_single_process_MiB"),
            encode_tree_rss_MiB=r.get("encode_tree_rss_MiB"), temporary_bytes=r["temporary_bytes"],
            archive_sha256=r["archive_sha256"], url=r["url"]))
    best = min(all_results.values(),key=lambda r:r["total_bytes"])
    cpu = min((r for r in all_results.values() if r["payload"]=="context" and r["mode"]=="tokens"),
              key=lambda r:r["total_bytes"])
    require(best["name"] == selected[0]["name"],"Add missing best model to the publishing list")
    if strict:
        require({BASE,DOUBLE,SIX,SINGLE}=={r["name"] for r in packages},
                "Independent decoder manifest missing or changed")
        require(best["name"] in SHIP and cpu["name"] in SHIP, "Package the best CPU and overall results")
        cloud={r["id"]:r for r in read(out/"reports/swanlab.json")}
        for name,row in train.items():
            item=cloud[urls[name].rsplit("/",1)[-1]]
            for field in ("train/loss","train/acc"):
                require(item["series"][field]==row["samples"], f"Cloud curve incomplete: {name} {field}")
            for field,count in item["series"].items():
                checked=item.get("compared",{}).get(field)
                require(checked and checked["n"]==count and checked["max_abs"]<1e-7,
                        f"Unverified cloud values: {name} {field}")
            if name in PROFILES:
                coding=item.get("coding",{})
                require(len(coding)==5 and all(v["matched_steps"]==v["expected"]==v["found"]>0 and
                        v["max_abs"]<1e-7 for v in coding.values()),"Coding progress incomplete: "+name)
            if name not in PROFILES or PROFILES[name]==LINKS[SINGLE]:
                require(any(k.startswith("restored/") for k in item["media"]), f"Missing preview: {name}")
        require(read(reports/(SINGLE+".json"))["encode"]["online_hits"]==train["r2-han4096-replay6"]["hits"],
                "Single GPU training mismatch")
    tab(tables/"all-archives.csv",sorted(all_results.values(),key=lambda r:r["total_bytes"]))
    for name,items in [("comparison",selected),("deployments",packages),("samples",sample_rows),
                       ("bit-budget",groups),("tree-accuracy",tree_details)]:
        tab(tables/f"{name}.csv",items)
    return dict(records=len(all_results), recovery_trials=sum(r["repeats"] for r in all_results.values()),
                best=best["name"], best_cpu=cpu["name"], best_bytes=best["total_bytes"], baseline_bytes=32071340,
                data_bytes=SIZE, characters=CHARS, target_sha256=TARGET, per_character_goal=GOAL*8/CHARS,
                sample_pairs=len(sample_rows), training_reports=len(train), overview="reports/round2-overview.html", interrupted=TRIPLE)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work",type=Path,default=Path("work"))
    p.add_argument("--out",type=Path,default=Path("work/delivery/round2"))
    p.add_argument("--draft",action="store_true",help="allow intermediate results before the final verifications")
    a=p.parse_args()
    stats=history(a.work/"reports",a.out)
    latest=normalized(a.work,a.out,not a.draft)
    result=json.dumps(dict(**latest,history=stats),indent=2)
    (a.out/"statistics/summary.json").write_text(result+"\n",encoding="utf-8")
    from publication.timeline import build as timeline
    timeline(a.out,not a.draft)
    print(result)


if __name__=="__main__":
    main()
