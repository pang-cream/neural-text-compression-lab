"""Audit the release folder independently of the lab's data and training files."""
import argparse
import csv
from hashlib import sha256
from html.parser import HTMLParser
import json
from pathlib import Path, PurePosixPath
import re
import subprocess
import sys
import tarfile
from tempfile import TemporaryDirectory
from urllib.parse import unquote, urlsplit

from bridge_codec import load_archive, unpack
from bridge_report import record
from dense.size_report import bind_decoder
from dense.snapshot import digest
from publication.collect import (BASE, CHARS, GOAL, PROFILES, RAW, SHIP, SIZE, TARGET,
                                 TRIPLE, move_copy, read, require, tab)
from publication.inputs import read_dataset

TEXT = {".txt", ".py", ".cpp", ".hpp", ".cu", ".c", ".md", ".json", ".html", ".csv", ".sh"}
BLOCKED = {".git", ".env", ".venv", "__pycache__", "swanlog", "logs", "traces", "unverified"}
PRIVATE = re.compile(rb"(?i)(?:/home/[a-z_0-9.-]+/|(?:172\.(?:1[6-9]|2\d|3[0-1])|192\.168)\.\d+\.\d+"
                     rb"|BEGIN (?:RSA |OPENSSH |EC )?PRIVATE KEY|(?:api[_-]?key|password|secret|bearer)"
                     rb"\s*[=:]\s*['\"]?[a-z0-9+/_.-]{10,}|hf_[a-z0-9]{30,})")


def rows(root, stem):
    with (root/"statistics"/(stem+".csv")).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def members(path):
    files = {}
    with tarfile.open(path, "r:xz") as tg:
        for m in tg:
            parts = PurePosixPath(m.name)
            require(m.isreg() and not parts.is_absolute() and len(parts.parts)>1 and
                    ".." not in parts.parts and str(parts)==m.name and
                    0 <= m.size < 64 * 1024**2 and m.name not in files, f"Unexpected member in {path}")
            files[m.name] = tg.extractfile(m).read()
    prefix, = set(x.split("/",1)[0] for x in files)
    content = {k.split("/",1)[1]:v for k,v in files.items()}
    claim = content.pop("SHA256SUMS")
    expected = "".join(f"{sha256(content[k]).hexdigest()}  {k}\n" for k in sorted(content)).encode()
    require(claim==expected, f"Bad package manifest {path}")
    return prefix,content


def stage_source(root):
    """Write a source archive and an equivalent plain directory. Never publish them."""
    from release import collect
    source=root/"source"
    source.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(dir=source) as tmp:
        package=Path(tmp)/"source.tar.xz"
        subprocess.run([sys.executable,"release.py","source",str(package)],check=True)
        prefix,blobs=members(package)
        reference=collect("source","2026122102")
        reference.pop("SHA256SUMS")
        require(prefix=="bilstm-byte-codec" and blobs==reference, "Inconsistent source release")
        stage=source/"github"
        if stage.exists():
            require({f.relative_to(stage).as_posix() for f in stage.rglob("*") if f.is_file()}==set(blobs),
                    "Existing source tree has edits or additional files. Rebuild into a clean folder.")
            require(all((stage/n).read_bytes()==v for n,v in blobs.items()),
                    "Refusing to overwrite an edited source tree")
        else:
            for name,content in blobs.items():
                dest=stage/name
                dest.parent.mkdir(parents=True,exist_ok=True)
                dest.write_bytes(content)
                dest.chmod(0o755 if name.endswith(".sh") else 0o644)
        move_copy(package,source/package.name)
    move_copy(Path("publication/RELEASE.md"),root/"发布前核对.md")
    move_copy(Path("publication/STATISTICS.md"),root/"statistics/README.md")


class Page(HTMLParser):
    def __init__(self):
        super().__init__()
        self.refs=[]
        self.ids=set()

    def handle_starttag(self, tag, attrs):
        params=dict(attrs)
        if "id" in params:
            self.ids.add(params["id"])
        for key in ("href","src"):
            if key in params:
                self.refs.append(params[key])


def links(root, path, creating):
    if path.suffix==".md":
        refs=re.findall(r"\]\(([^)\n]+)\)",path.read_text(encoding="utf-8"))
        ids=None
    else:
        html=Page()
        html.feed(path.read_text(encoding="utf-8"))
        refs=html.refs
        ids=html.ids
    for ref in refs:
        parts=urlsplit(ref)
        if parts.scheme:
            require(parts.scheme=="https" and parts.hostname and not parts.username, f"Bad URL in {path}")
            continue
        if not parts.path and parts.fragment and ids is not None:
            require(parts.fragment in ids,f"Missing fragment: {ref} in {path}")
            continue
        target=(path.parent/unquote(parts.path)).resolve()
        require(target.is_relative_to(root) and
                (target.is_file() or (creating and target==root/"SHA256SUMS")), f"Broken link: {path.name} => {ref}")


def files_in(root):
    files={}
    for path in sorted(root.rglob("*")):
        rel=path.relative_to(root)
        require(not path.is_symlink() and not BLOCKED.intersection(rel.parts)
                and not path.name.startswith("._"), f"Unexpected file: {rel}")
        if path.is_dir():
            continue
        require(path.is_file() and path.suffix not in (".log",".pt",".pkl",".pyc",".pem",".key")
                and "\n" not in str(rel) and "\\" not in str(rel), rel)
        files[rel.as_posix()]=path
    return files


def review_files(root,creating):
    files=files_in(root)
    for name,path in files.items():
        if path.suffix in TEXT and path!=root/"statistics/files.csv":
            require(not PRIVATE.search(path.read_bytes()),f"Check for machine data in {name}")
        if path.suffix in (".md",".html"):
            links(root,path,creating)
        if path.name.endswith(".tar.xz"):
            prefix,blobs=members(path)
            if name=="source/source.tar.xz":
                tree=root/"source/github"
                require(prefix=="bilstm-byte-codec" and
                        {k:v.read_bytes() for k,v in files_in(tree).items()}==blobs,
                        "The plain code and the tarball differ")
            for k,v in blobs.items():
                require(not PRIVATE.search(v), f"Check package member: {name} {k}")
    inventory=[]
    for name,path in files.items():
        if name in ("SHA256SUMS","statistics/files.csv"):
            continue
        inventory.append(dict(file=name,bytes=path.stat().st_size,sha256=digest(path)))
    if creating:
        tab(root/"statistics/files.csv",inventory)
    require([{**r,"bytes":int(r["bytes"])} for r in rows(root,"files")]==inventory, "File index mismatch")
    digests={r["file"]:r["sha256"] for r in inventory}
    digests["statistics/files.csv"]=digest(root/"statistics/files.csv")
    content="".join(f"{digests[name]}  {name}\n" for name in sorted(digests))
    if creating:
        (root/"SHA256SUMS").write_text(content,encoding="utf-8")
    require(content==(root/"SHA256SUMS").read_text(encoding="utf-8"),"Bundle digest mismatch")
    print(len(digests), "checksums,",sum(x["bytes"] for x in inventory),"bytes excluding both file lists")


def review_data(root):
    from PIL import Image
    from openpyxl import load_workbook
    t=read(root/"statistics/summary.json")
    ref, cuts=read_dataset(root/"dataset")
    require(t["characters"]==len(ref.decode("utf-8"))==CHARS and len(cuts)==11693, "Corpus")
    raw=ref.decode("utf-8")
    del ref
    table={r["name"]:r for r in rows(root,"comparison")}
    history={r["name"]:r for r in rows(root,"all-archives")}
    models=read(root/"reports/swanlab.json")
    web={m["url"]:m for m in models if m["state"]=="FINISHED"}
    require((root/t["overview"]).is_file() and t["best"] in history and TRIPLE not in history and t["records"]==len(history) and
            t["recovery_trials"]==sum(int(r["repeats"]) for r in history.values()), "History totals")
    chronology=rows(root,"timeline")
    require(len(chronology)==18 and t["best_bytes"]==min(int(r["total_bytes"]) for r in chronology
            if r["corpus"].startswith("B")), "Incomplete research timeline")
    for i,r in enumerate(chronology,1):
        event=web[r["url"]]
        require(event["created_cn"]==r["created_cn"] and event["id"]==r["run_id"] and int(r["stage"])==i
                and (root/"statistics"/r["evidence"]).is_file(), "Inconsistent research event")
        if r["total_bytes"]:
            require(abs(int(r["total_bytes"])/int(r["input_bytes"])-float(r["ratio"]))<1e-12,"Timeline ratio")
    for name,r in history.items():
        record_file=root/"reports/normalized"/(name+".json")
        obj=read(record_file)
        res=record(name,obj)
        require(res["source_bytes"]==SIZE and res["files"]==1 and res["sha256"]==TARGET and
                res["total_bytes"]==int(r["total_bytes"]) and res["repeats"]==int(r["repeats"]), name)
    require(set(SHIP)=={f.stem for f in (root/"archives").glob("*.brg")}, "Unexpected archive selection")
    require(t["best_bytes"]==min(int(r["total_bytes"]) for r in history.values())==
            int(table[t["best"]]["total_bytes"]) and int(table[BASE]["total_bytes"])==32071340, "Winner")
    for k,r in table.items():
        n=int(r["total_bytes"])
        require(n==sum(int(r[x]) for x in ("main","weights","extra","other")) and (k==BASE or r["url"] in web) and
                int(r["remaining"])==n-GOAL and abs(float(r["ratio"])-n/SIZE)<1e-12 and
                abs(float(r["bpc"])-8*n/CHARS)<1e-12 and
                abs(float(r["decode_MB_s"])*float(r["decode_s"])*1e6-SIZE)<1e-3, "Accounting "+k)
        if k not in SHIP:
            continue
        item=root/"archives"/(k+".brg")
        require(n==item.stat().st_size and r["archive_sha256"]==digest(item), k)
        spec,parts=load_archive(item)
        desc=json.loads(unpack(parts["manifest"]))
        source=read(root/"reports/normalized"/(k+".json"))
        enc=source["encode"]
        lengths={part:len(v) for part,v in parts.items()}
        lengths["header"]=n-sum(lengths.values())
        require(spec==enc["spec"] and enc["segments"]==lengths and
                desc["bytes"]==SIZE and desc["sha256"]==TARGET
                and source["verification"]["verified"] and len(desc["files"])==1
                and desc["files"][0]["path"]=="wiki30m.txt", "Inner archive "+k)
    for r in rows(root,"deployments"):
        v=history[r["name"]]
        item=dict(name=r["name"],total_bytes=int(v["total_bytes"]),source_bytes=SIZE,
                  decoder_manifest_sha256=v["decoder_manifest_sha256"],decoder_package=None,further_zstd=None)
        bind_decoder(item,root/"runtime"/r["decoder_package"])
        require(int(r["deployment_bytes"])==item["deployment_bytes"] and
                r["decoder_sha256"]==item["decoder_sha256"], "Runtime mismatch")
    sample_rows=rows(root,"samples")
    require(len(sample_rows)==t["sample_pairs"]==6*(len(table)-1),"Sample count")
    for r in sample_rows:
        j,n=int(r["offset"]),int(r["chars"])
        require(raw[j:j+n].replace(chr(30),"〈分隔〉")==r["original"]==r["restored"],r["name"])
    for folder in ("byte-experiments","character-anchors","architectures"):
        for r in rows(root,folder):
            h=read(root/"reports/history"/r["report"])
            if folder=="byte-experiments":
                run=h["runs"]["xor" if r["model"]!="zstd 3" else "zstd"]
                require(run["verified"] and run["sha256"]==RAW,r["report"])
            else:
                require(h["verification"]["verified"] and h["verification"]["sha256"]==RAW,r["report"])
    for p in (root/"article/images").glob("*.png"):
        with Image.open(p) as img:
            require(img.width==1680,p)
            img.verify()
    require(len(list((root/"article/images").glob("*.png")))==6,"Missing figures")
    book=load_workbook(root/"statistics/实验统计.xlsx",read_only=True)
    require(book["导读"]["C5"].value==t["best_bytes"] and book["归并文本对比"].max_row==len(table)+4
            and book["实验历程"].max_row==len(chronology)+4,
            "Workbook")
    book.close()
    for r in rows(root,"online-summary"):
        k=r["name"]
        rid=PROFILES[k] if k in PROFILES else table[k]["url"].rsplit("/",1)[-1]
        remote,=[m for m in models if m["id"]==rid and m["state"]=="FINISHED"]
        require(remote["series"]["train/loss"]==remote["series"]["train/acc"]==int(r["samples"])
                and (k in ("r2-han4096-wide14","r2-skip4096-replay12") or any(s.startswith("restored/") for s in remote["media"])),k)
        for field,n in remote["series"].items():
            check=remote["compared"][field]
            require(check["n"]==n and 0<=check["max_abs"]<1e-7, f"Unverified curve {k}: {field}")
    print("Corpus, archives, deployment costs, samples, release tables and experiment links checked")


def review_models(root):
    from publication.weights import load_fixed, online, verify_bytes
    import torch
    torch.set_num_threads(4)
    fixed=root/"weights/fixed"
    for m in read(fixed/"index.json"):
        net,config=load_fixed(fixed/m["file"])
        for r in config["deployments"]:
            name=Path(r["archive"]).stem
            require(verify_bytes(config,net,root/"archives"/r["archive"],
                                 root/"reports/normalized"/(name+".json"))==r,name)
        del net
    require(len(read(fixed/"index.json"))==4 and not (root/"weights/online").exists(),"Weight selection")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("delivery",type=Path,nargs="?",default=Path("work/delivery/round2"))
    p.add_argument("--stage-source",action="store_true",help="stage a read-only copy of project sources")
    p.add_argument("--seal",action="store_true",help="generate the asset inventory and SHA256SUMS after validation")
    p.add_argument("--weights",action="store_true",help="also check every tensor (requires torch and safetensors)")
    a=p.parse_args()
    dest=a.delivery.resolve()
    if a.stage_source:
        stage_source(dest)
    review_data(dest)
    if a.weights or a.seal:
        review_models(dest)
    review_files(dest,a.seal)


if __name__=="__main__":
    main()
