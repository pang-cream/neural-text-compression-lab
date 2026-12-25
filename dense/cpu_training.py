"""Retrieve loss and accuracy from verified CPU runs without retaining a model.

Single-tree encoders record accumulated output byte counts and greedy hits once
per million input symbols. Their rate is a length-based estimate of NLL.
Multi-tree encoders log exact conditional NLL. The transitional two-tree
version can recover the same metrics from its encoder-only probability paths.
"""
import argparse
from hashlib import sha256
from html import escape
import json
import math
from pathlib import Path
import re

import numpy as np


def from_logs(encoder,decoder,n,size):
    def points(text):
        return [tuple(map(int,m)) for m in re.findall(
            r"tokens=(\d+) bytes=(\d+) [^\n]*?path_hits=(\d+)",text)]
    a,b=points(encoder),points(decoder)
    if not a or len(a)!=len(b) or a[-1][0]!=n or b[-1][1]!=size:
        raise ValueError("CPU logs do not cover the complete payload")
    prev=hits=total=0
    curve=[]
    for (end,x,t),(idx,y,u) in zip(a,b,strict=True):
        if (idx!=end or u!=t or abs(y-x)>8 or not prev<end<=n or not total<=y<=size
                or not 0<=t-hits<=end-prev):
            raise ValueError("Inconsistent encoding or recovery counters")
        length=end-prev
        curve.append(dict(end=end,count=length,acc=(t-hits)/length,
                          loss=(y-total)*8*math.log(2)/length))
        prev,hits,total=end,t,y
    return dict(hits=hits,acc=hits/n,loss=total*8*math.log(2)/n,rows=curve,estimated=True)


def from_path(path,info,expected):
    n,depth=info["count"],info["depth"]
    if not 9<=depth<=13 or path.stat().st_size!=n*28:
        raise ValueError("Incomplete or unsupported CPU training path")
    data=np.memmap(path,mode="r",dtype="<u2",shape=(n,14))
    if sha256(data[:,0].tobytes()).hexdigest()!=info["symbol_sha256"]:
        raise ValueError("Wrong vocabulary or symbol order")
    hits=0
    cost=0.
    curve=[]
    for i in range(0,n,262144):
        row=data[i:i+262144]
        good=np.ones(len(row),dtype=bool)
        spent=0.
        for j in range(depth):
            bit=(row[:,0]>>(depth-j-1))&1
            p=row[:,j+1]
            if np.any((p<1)|(p>=32768)):
                raise ValueError("Invalid conditional probability")
            good&=(p<16384)==bit
            prob=np.where(bit,32768-p,p)
            spent-=np.log(prob*(1./32768)).sum(dtype=np.float64)
        count=int(good.sum())
        end=i+len(row)
        curve.append(dict(end=end,count=len(row),loss=spent/len(row),acc=count/len(row)))
        hits+=count
        cost+=spent
    if abs(cost/math.log(2)-expected)>.02:
        raise ValueError("Training path disagrees with the recorded codelength")
    return dict(hits=hits,acc=hits/n,loss=cost/n,rows=curve,estimated=False)


def summarize(raw,logs,path=None):
    verify=raw["verification"]
    e,d=raw["encode"],raw["decode"]
    if (not verify.get("verified") or verify["bytes"]!=e["source_bytes"] or
            not verify["sha256"]==e["source_sha256"]==d["sha256"] or
            e["spec"]["payload_codec"]!="context"):
        raise ValueError("Expected a verified CPU context benchmark")
    info=e["spec"]["adaptive"]
    if e.get("branch_curve"):
        if e["branch_quality"]!=d["branch_quality"]:
            raise ValueError("Decoder greedy accuracy disagrees")
        row=dict(**e["branch_quality"][0],rows=e["branch_curve"],estimated=False)
    elif "stack" in info:
        if not path:
            raise ValueError("Need the original first.path for an early two-vocabulary experiment")
        row=from_path(path,info,e["tree_costs"]["first_bits"])
    else:
        row=from_logs((logs/e["context_log"]).read_text(),(logs/d["context_log"]).read_text(),
                      info["count"],e["segments"]["tokens"])
    row.update(symbols=info["count"],policy=e["spec"].get("order_policy","frequency"),
               seconds=e["seconds"],encoding_MB_s=e["MB_s"],bytes=e["archive_bytes"],
               source_sha256=verify["sha256"],archive_sha256=e.get("archive_sha256"),
               tree_count=(2+len(info["stack"].get("extra_policies",[]))) if "stack" in info else 1)
    return row


def render(row):
    detail=("根据算术码流实际读入字节数估计，各段受编码器缓冲和结尾字节影响。"
            if row["estimated"] else "用实际分支的 15 位条件概率累加负对数似然。")
    return f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<title>在线 CPU 训练</title><style>body{{font:15px/1.7 system-ui;color:#17314a;max-width:58em}}</style>
<h2>在线训练 · 首套词表 {escape(row['policy'])}</h2>
<p>首套词表的下一符号贪心命中率 <b>{row['acc']:.4%}</b>，命中 {row['hits']:,} / {row['symbols']:,}。
每个符号平均损失 <b>{row['loss']:.5f}</b> nats。{detail}</p>
<p>每段独立统计，最多 {row["rows"][0]["count"]:,} 个符号。每步用已还原的历史选择概率较高的子树，
平局选左。只有真实路径上每一步都选对才算命中。该贪心规则与遍历整个词表求概率最大值的结果可能不同。
长尾字占两个符号。字形预测另以已知基础字为条件。</p>
<p>共 {row['tree_count']} 套词表。训练随编码进行，整包 {row['bytes']:,} 字节，
编码 {row['seconds']:,.2f} 秒，{row['encoding_MB_s']:.5f} MB/s。完整解码已逐字节校验。</p></html>"""


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("report",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("--logs",type=Path,default=Path("work/logs/benchmark/dense"))
    p.add_argument("--path",type=Path)
    p.add_argument("--publish",metavar="RUN_ID",help="resume the matching verified experiment")
    a=p.parse_args()
    if a.output.suffix!=".json" or a.output.resolve()==a.report.resolve():
        p.error("Choose a separate JSON report")
    data=summarize(json.loads(a.report.read_text()),a.logs,a.path)
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(json.dumps(data,indent=2)+"\n")
    html=a.output.with_suffix(".html")
    html.write_text(render(data),encoding="utf-8")
    print(a.report.stem,data["hits"],data["acc"],data["loss"],flush=True)
    if a.publish:
        import swanlab
        run=swanlab.init(workspace="pang_cream",project="Interesting",id=a.publish,resume="must",
                         log_dir="work/logs/swanlab",mode="cloud")
        for i,row in enumerate(data["rows"],start=1):
            run.log({"train/acc":row["acc"],"train/loss":row["loss"]},step=i)
        run.log({"results/训练速度与指标说明":swanlab.Html(html)},step=len(data["rows"])+1)
        run.finish()


if __name__=="__main__":
    main()
