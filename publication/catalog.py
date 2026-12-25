"""Check and tabulate stored coefficients, research copies and whole-archive zstd trials."""
import argparse
import json
from pathlib import Path
import struct

from dense.snapshot import digest
from publication.collect import (DOUBLE, FAST, LSTM, PROFILES, RUNS, SINGLE, SIX, TARGET,
                                 TRIPLE, move_copy, read, require, tab)
from publication.figures import csv_rows


def file_record(root, location, original):
    path = root / location / original["file"]
    require(path.is_file() and not path.is_symlink() and path.stat().st_size == original["bytes"]
            and digest(path) == original["sha256"], path)
    with path.open("rb") as f:
        n, = struct.unpack("<Q", f.read(8))
        require(0 < n < path.stat().st_size-8, path)
        fields = json.loads(f.read(n))
    fields.pop("__metadata__")
    return dict(file=f"{location}/{path.name}", parameters=original["parameters"],
                bytes=original["bytes"], tensors=len(fields), sha256=original["sha256"])


def weight_rows(out, results, strict):
    folder = out / "weights"
    fixed = folder / "fixed"
    rows, indexed, stored = [], {}, {}
    for w in read(fixed / "index.json"):
        info = read((fixed / w["file"]).with_suffix(".json"))
        require(w["source_sha256"] == TARGET and all(info[k] == v for k,v in w.items()), w["file"])
        item = file_record(folder, "fixed", w)
        indexed[item["file"]] = item["bytes"]
        for d in w["deployments"]:
            name = Path(d["archive"]).stem
            report = read(out / "reports/normalized" / (name+".json"))
            require(d["identical"] and d["archive_sha256"] == results[name]["archive_sha256"]
                    and d["bytes"] == report["encode"]["segments"][d["segment"]], name)
            stored[name] = stored.get(name, 0) + d["bytes"]
            rows.append(dict(archive=name, role="固定模型" if w["role"]=="bridge" else "保留流 GRU",
                             **item, dtype=w["dtype"], profile=d["precision"], stored=d["bytes"],
                             url=w["training_runs"][-1],
                             note="共用文件，按配对归档分别列出" if len(w["deployments"])>1
                             else "与归档中的量化符号及尺度相同"))
    require(len(indexed)==4 and len(rows)==5, "Expected 4 fixed checkpoints in 5 segments")
    for name, n in stored.items():
        require(n==int(results[name]["weights"]), "Weight cost mismatch")
    online = folder / "online"
    if (online / "snapshot.json").exists():
        snap = read(online / "snapshot.json")
        report = read(out / "reports/normalized" / (TRIPLE+".json"))
        require(snap["archive_sha256"]==results[TRIPLE]["archive_sha256"]
                and snap["target_sha256"]==TARGET and snap["models"]==report["decode"]["snapshots"]
                and digest(online/"base-vocabulary.tsv")==snap["base_vocabulary_sha256"], TRIPLE)
        for (key,run),m in zip(PROFILES.items(),snap["models"],strict=True):
            item = file_record(folder, "online", m)
            indexed[item["file"]] = item["bytes"]
            require(m["parameters"]==sum(m["by_dtype"].values()) and m["tensors"]==item["tensors"],key)
            rows.append(dict(archive=TRIPLE, role="在线末态", **item, dtype=" + ".join(m["by_dtype"]),
                             profile=m["profile"], stored=0, url=RUNS+run,
                             note="研究用，解码从初态开始"))
        require(sum(r["parameters"] for r in rows if r["archive"]==TRIPLE)==
                int(results[TRIPLE]["neural_params"]), "Parameter count differs from the archive report")
    elif strict:
        require(TRIPLE not in results, "Incomplete online snapshots")
    tab(out/"statistics/weights.csv",rows)
    return {"fixed_files":4, "online_files":len(indexed)-4, "safetensors_bytes":sum(indexed.values()),
            "fixed_bytes":sum(v for k,v in indexed.items() if k.startswith("fixed/")),
            "online_bytes":sum(v for k,v in indexed.items() if k.startswith("online/"))}


def wrappers(work, out, results, strict):
    source = work / "reports/normalized"
    trials, checked = [], {}
    for f in (source / f"wrap-{FAST}.json",):
        if not f.is_file() and not strict:
            continue
        for d in read(f):
            name = Path(d["name"]).stem
            r = results[name]
            require(name not in checked and d["source_sha256"]==TARGET and
                    d["archive_sha256"]==r["archive_sha256"] and d["archive_bytes"]==int(r["total_bytes"]), name)
            checked[name] = {x["level"] for x in d["trials"]}
            require(d["best_bytes"] == min([d["archive_bytes"]]+[t["bytes"] for t in d["trials"]]), name)
            full = d.get("verification", {})
            if full:
                require(full["verified"] and full["sha256"]==TARGET, "Outer layer source mismatch")
                best = work/"archives/normalized/zstd"/(d["name"]+".zst")
                require(digest(best)==d["best_sha256"] and best.stat().st_size==d["best_bytes"], best)
            for t in d["trials"]:
                require(t["verified"] and t["bytes"]-d["archive_bytes"]==t["delta"], name)
                trials.append(dict(name=name, level=t["level"], before=d["archive_bytes"], after=t["bytes"],
                              delta=t["delta"], roundtrip=t["verified"],
                              verified=True if full and t["level"]==d["level_used"] else None,
                              encode_s=t["encode_s"], decode_s=t["decode_s"],
                              zstd=".".join(map(str,d["zstd"]))))
        move_copy(f, out/"reports/outer"/f.name)
    if strict:
        require(checked[FAST] and any(r.get("verified") for r in trials),"Missing outer report")
    tab(out/"statistics/outer-zstd.csv",trials)
    return len(trials)


def catalog(work, out, strict):
    results = {r["name"]:r for r in csv_rows(out, "comparison")}
    counts = weight_rows(out, results, strict)
    counts["outer_tests"] = wrappers(work, out, results, strict)
    (out/"statistics/assets.json").write_text(json.dumps(counts,indent=2)+"\n")
    for src,dest in (("DATASET.md","dataset"), ("WEIGHTS.md","weights")):
        move_copy(Path(src),out/dest/"README.md")
    print(counts)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work",type=Path,default=Path("work"))
    p.add_argument("--out",type=Path,default=Path("work/delivery/round2"))
    p.add_argument("--draft",action="store_true")
    a=p.parse_args()
    catalog(a.work,a.out,not a.draft)
