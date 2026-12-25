"""Static size comparison. Require matching original bytes and a verified archive."""
import argparse
import csv
from hashlib import sha256
from html import escape
import json
from pathlib import Path
import tarfile

from bridge_report import record


def verified(report, archives):
    result = json.loads(report.read_text(encoding="utf-8"))
    row = record(report.stem, result)
    packed = result["encode"]
    if not packed["spec"].get("normalized_target"):
        raise ValueError("Expected --normalized")
    path = archives / (report.stem+".brg")
    if path.stat().st_size != row["total_bytes"]:
        raise ValueError(f"Wrong size for {path}")
    digest = sha256(path.read_bytes()).hexdigest()
    if packed.get("archive_sha256",digest) != digest:
        raise ValueError(f"Wrong digest for {path}")
    row["archive_sha256"] = digest
    row["chars"] = packed.get("tokens")
    row["further_zstd"] = row["zstd_delta"] = row["zstd_level"] = None
    row["further_MB_s"] = None
    row["context"] = packed["spec"].get("order_policy")
    row["low_bits"] = packed.get("hint_bits_per_target")
    row.update(decoder_package=None,decoder_sha256=None,decoder_bytes=None,
               deployment_bytes=None,deployment_ratio=None)
    return row


def bind_decoder(row, path):
    """Require the exact source and runtime manifest used for full verification."""
    from pathlib import PurePosixPath
    measured=row.get("decoder_manifest_sha256")
    if not measured or row["decoder_package"]:
        raise ValueError(f"Expected one independently tested decoder for {row['name']}")
    members={}
    root=None
    with tarfile.open(path,mode="r:xz") as package:
        for item in package:
            key=PurePosixPath(item.name)
            if (not item.isreg() or len(key.parts)<2 or key.parts[0] not in ("decoder","gpu-decoder")
                    or ".." in key.parts or key.as_posix()!=item.name or item.size>64*1024**2
                    or (root is not None and key.parts[0]!=root)):
                raise ValueError(f"Invalid decoder member {item.name}")
            root=key.parts[0]
            relative=key.relative_to(key.parts[0]).as_posix()
            if relative in members:
                raise ValueError(f"Duplicate package member {relative}")
            members[relative]=package.extractfile(item).read()
    manifest=members.pop("SHA256SUMS")
    expected="".join(f"{sha256(data).hexdigest()}  {key}\n"
                     for key,data in sorted(members.items())).encode()
    if expected!=manifest or sha256(manifest).hexdigest()!=measured:
        raise ValueError(f"Decoder was not the tested build for {row['name']}")
    size=path.stat().st_size
    row.update(decoder_package=path.name,decoder_sha256=sha256(path.read_bytes()).hexdigest(),
               decoder_bytes=size,deployment_bytes=length(row)+size,
               deployment_ratio=(length(row)+size)/row["source_bytes"])


def extra_layers(items, reports, archives):
    for file in reports:
        for data in json.loads(file.read_text(encoding="utf-8")):
            root = Path(data["name"]).stem
            if root not in items:
                continue
            row = items[root]
            if (data["archive_sha256"] != row["archive_sha256"]
                    or data["source_sha256"] != row["sha256"]
                    or data["archive_bytes"] != row["total_bytes"]
                    or not all(t["verified"] for t in data["trials"])):
                raise ValueError(f"Outer verification failed at {file}")
            best = min(data["trials"], key=lambda t:t["bytes"])
            row["zstd_delta"] = best["bytes"]-row["total_bytes"]
            row["zstd_level"] = best["level"]
            if best["bytes"] >= row["total_bytes"]:
                continue
            check = data.get("verification",{})
            if not check.get("verified"):
                continue
            path = archives/"zstd"/(root+".brg.zst")
            if (check["sha256"] != row["sha256"] or check["bytes"] != row["source_bytes"]
                    or sha256(path.read_bytes()).hexdigest() != data["best_sha256"]
                    or path.stat().st_size != best["bytes"] or best["bytes"] != data["best_bytes"]):
                raise ValueError(f"Incorrect second pass at {file}")
            row["further_zstd"] = data["best_bytes"]
            row["further_MB_s"] = data["decode_MB_s"]


def length(row):
    return row["further_zstd"] or row["total_bytes"]


def method(row):
    if row["mode"]=="zstd":
        return "zstd 整包基线"
    if row["mode"]=="tokens":
        if row.get("third_profile"):
            return "三路在线 Transformer · 双词表"
        if row.get("peer_profile"):
            return "双路在线 Transformer"
        if row["online_params"]:
            return "在线 Transformer"
        label="CPU 在线 LSTM" if row.get("mixer")=="lstm" else "CPU 自适应"
        return label+(f' · {row["tree_count"]} 套词表' if row.get("tree_count") else "")
    if row["mode"]=="prior":
        return f'已知低 {row["low_bits"]} 位 · 在线' if row["correction"]=="adaptive" else "频率基线"
    if row["low_bits"]:
        return f'低 {row["low_bits"]} 位已知'
    return "锚点已知"


def number(x, fmt=".5g"):
    return "—" if x is None else format(x,fmt)


def size_table(rows, target, baseline):
    limit=max(length(x) for x in rows)
    body=[]
    for r in rows:
        n=length(r)
        level=r["zstd_level"]
        delta=number(r["zstd_delta"],"+,")
        name=escape(r["name"])
        extra=" + zstd" if r["further_zstd"] else ""
        bar=(f'<div class="bar"><div style="width:{100*n/limit:.3f}%"></div>'
             f'<i style="left:{100*target/limit:.3f}%"></i></div>')
        body.append(f'<tr><td>{name}{extra}<div class="hint">{method(r)}</div></td>'
                    f'<td>{bar}</td><td><b>{n:,}</b></td><td>{n/r["source_bytes"]:.3%}</td>'
                    f'<td>{8*n/r["chars"]:.4f}</td><td>{1-n/baseline:.2%}</td>'
                    f'<td>{number(r["encode_MB_s"])}</td>'
                    f'<td>{number(r["further_MB_s"] or r["decode_MB_s"])}</td>'
                    f'<td>{delta} {f"({level})" if level else ""}</td></tr>')
    return "".join(body)


def render(rows, budget, baseline):
    top=rows[0]
    n=length(top)
    chars=top["chars"]
    data=top["source_bytes"]
    b=length(baseline)
    details=[]
    packages=[]
    for r in rows:
        weights=r["weights_B"]+r["stream_weights_B"]
        main=sum(r[k+"_B"] for k in ("tokens","hints","raw","joint","anchors","anchor_high","table"))
        side=r["edits_B"]+r["style_B"]+r["variants_B"]
        other=r["total_bytes"]-main-weights-side
        scores=" / ".join(number(r.get(key),".3%") for key in
                          ("online_accuracy","peer_accuracy","third_accuracy") if r.get(key) is not None)
        cols=(escape(r["name"]),f'{main:,}',f'{weights:,}',f'{side:,}',f'{other:,}',
              f'{r["total_bytes"]:,}',number(r["accuracy"],".4%"),number(r["spelling_accuracy"],".4%"),
              scores or "—")
        details.append("<tr>"+"".join(f"<td>{x}</td>" for x in cols)+"</tr>")
        if r.get("deployment_bytes"):
            line=(escape(r["name"]),f'{length(r):,}',escape(r["decoder_package"]),
                  f'{r["decoder_bytes"]:,}',f'<b>{r["deployment_bytes"]:,}</b>',
                  f'{r["deployment_ratio"]:.3%}',f'{r["deployment_bytes"]-budget:+,}')
            packages.append((r["deployment_bytes"],"<tr>"+"".join(f"<td>{x}</td>" for x in line)+"</tr>"))
    deployment=""
    if packages:
        deployment=("<h2>另计经核验的解码程序</h2><div class='scroll'><table><thead><tr>"
                    "<th>配置</th><th>归档 B</th><th>独立解码包</th><th>解码包 B</th>"
                    "<th>两文件合计 B</th><th>占目标文本</th><th>距目标 B</th></tr></thead><tbody>"
                    +"".join(s for _,s in sorted(packages))+"</tbody></table></div>"
                    "<p>每行是一种部署选择。解码包的全部文件与实际验证使用的清单逐一核对。"
                    "包括自编程序和所需的 LibNC 运行库，系统、编译器、Python、NumPy、zstandard、驱动和 CUDA 环境另装。"
                    "各行共享的程序按各自独立部署计费。</p>")
    diff = f'超过目标 {n-budget:,} B' if n>budget else f'比目标少 {budget-n:,} B'
    return f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>归并文本压缩实测</title>
<style>
*{{box-sizing:border-box}}body{{max-width:1380px;margin:0 auto;padding:22px 20px;color:#142e3b;font:14px/1.65 system-ui,sans-serif}}
h1{{font-size:25px;margin:0}}h2{{font-size:18px;margin:24px 0 10px}}
p,.hint{{color:#48606a}}.hint{{font-size:12px}}.cards{{display:flex;gap:12px;flex-wrap:wrap}}
.card{{padding:14px 18px;flex:1;min-width:210px;border-top:3px solid #007763;background:#edf7f6}}
.card strong{{display:block;font-size:22px}}.card:last-child{{border-color:#b7661a;background:#fff3e7}}
.scroll{{overflow:auto}}table{{border-collapse:collapse;width:100%;white-space:nowrap;font-variant-numeric:tabular-nums}}
td,th{{text-align:right;padding:7px 9px;border-bottom:1px solid #dce4e7}}
th{{background:#eff3f6}}th:first-child,td:first-child{{text-align:left}}tr:hover{{background:#f6faf9}}
.bar{{position:relative;min-width:110px;height:10px;background:#e5ebef}}.bar div{{height:100%;background:#088273}}
.bar i{{position:absolute;border-left:2px solid #ce6c1c;top:-4px;height:18px}}code{{overflow-wrap:anywhere}}
</style>
<h1>归并后中文语料的无损压缩</h1>
<p>同一个 UTF-8 文件，共 {data:,} B、{chars:,} 个字符。所有行均由新进程完整恢复，并通过逐字节比对和 SHA-256 校验。训练与还原覆盖同一批数据。</p>
<div class="cards"><div class="card">表内最小归档<strong>{n:,} B</strong>{escape(top["name"])}</div>
<div class="card">占归并文本<strong>{n/data:.3%}</strong>比 {escape(baseline["name"])} 小 {1-n/b:.2%}</div>
<div class="card">当前每字符位数<strong>{8*n/chars:.4f} bit</strong>目标 {8*budget/chars:.4f} bit</div>
<div class="card">目标 {budget:,} B<strong>{n/budget:.3f} 倍</strong>{diff}</div></div>
<h2>完整归档大小与恢复速度</h2>
<div class="scroll"><table><thead><tr><th>配置与条件</th><th>绿条为大小，橙线为目标</th><th>选用 B</th><th>占目标文本</th><th>位/字符</th><th>比基线小</th>
<th>内层编码 MB/s</th><th>恢复 MB/s</th><th>外层增减 B（级别）</th></tr></thead>
<tbody>{size_table(rows,budget,b)}</tbody></table></div>
<p>MB 按 1,000,000 B 计算。完整恢复包括读档、模型重建、解码、哈希核对及写出。多卡编码速度累加各路训练耗时，并行时间另见汇总表。负数表示外层 zstd 能节省空间。只采用通过外层和全文双重校验的较小版本。外层编码时间另见对应 JSON。</p>
{deployment}
<h2>内层每段占用和不同任务的预测命中率</h2>
<div class="scroll"><table><thead><tr><th>配置</th><th>主流或提示 B</th><th>全部保存权重 B</th><th>字形与纠错 B</th>
<th>索引词表等 B</th><th>合计 B</th><th>已知低位或锚点</th><th>已知基础字形</th><th>在线下一符号</th></tr></thead>
<tbody>{''.join(details)}</tbody></table></div>
<p>三种命中率的输入条件和分母不同。字形模型看得到已解出的基础字文本，部分版本另有多数提示或成对提示。多路在线预测分别列出。在线网络由两端重新训练，归档权重为零时仍需要运行内存。分隔符 U+001E 保留。目标没有包含归并前的标点和空白写法。</p>
<p>全文 SHA-256　<code>{escape(top["sha256"])}</code></p></html>"""


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("files",type=Path,nargs="+")
    p.add_argument("--archives",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--outer",nargs="*",type=Path,default=[])
    p.add_argument("--baseline",default="zstd-22")
    p.add_argument("--budget",type=int,default=5_000_000)
    p.add_argument("--package",action="append",default=[],metavar="REPORT=PATH",
                   help="add a decoder to a deployment total after checking the tested file hashes")
    p.add_argument("--publish",action="store_true")
    p.add_argument("--run-id")
    p.add_argument("--step",type=int,default=1)
    args=p.parse_args()
    items={f.stem:verified(f,args.archives) for f in args.files}
    if (len(items)!=len(args.files) or args.baseline not in items or args.budget<1
            or args.output.suffix!=".html"):
        p.error("Select distinct inputs, include the baseline, specify an HTML output and positive budget")
    chars={r["chars"] for r in items.values() if r["chars"]}
    keys={(r["source_bytes"],r["sha256"],r["files"]) for r in items.values()}
    if len(chars)!=1 or len(keys)!=1:
        p.error("Use the same normalized source throughout")
    extra_layers(items,args.outer,args.archives)
    for arg in args.package:
        name,sep,path=arg.partition("=")
        if not sep or name not in items:
            p.error("Specify --package with a verified report stem and decoder package path")
        bind_decoder(items[name],Path(path))
    rows=sorted(items.values(),key=length)
    for row in rows:
        row["chars"]=next(iter(chars))
        row["selected_bytes"]=length(row)
        row["selected_ratio"]=length(row)/row["source_bytes"]
        row["selected_bits_per_char"]=length(row)*8/row["chars"]
    page=render(rows,args.budget,items[args.baseline])
    args.output.parent.mkdir(exist_ok=True,parents=True)
    args.output.write_text(page,encoding="utf-8")
    with args.output.with_suffix(".csv").open("w",encoding="utf-8",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f'{len(rows)} rows. Best {rows[0]["name"]} {length(rows[0])} B',flush=True)
    if args.publish:
        import swanlab
        run=swanlab.init(workspace="pang_cream",project="Interesting",mode="cloud",id=args.run_id,
                         resume="must" if args.run_id else None,log_dir="work/logs/swanlab")
        run.log({"results/归档大小和5MB目标":swanlab.Html(args.output)},step=args.step)
        run.finish()


if __name__=="__main__":
    main()
