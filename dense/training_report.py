"""Recover independent loss/accuracy curves from a completed NNCP encoder.

This reads a training trace only. Its results neither count as an archive nor
substitute for a fresh decoder run in bridge_bench.py.
"""
import argparse
from hashlib import sha256
from html import escape
import json
import math
from pathlib import Path

import numpy as np

from dense.prepare import inspect
from online_payload import PROFILES, ROOT, command, parameters


def measurements(entries, block, replay):
    # The enwik8 training profile runs 64 independent lanes of 64 symbols.
    # A partial final block has no replay. Derive counts using the exact
    # blocking in NNCP's retrain_block(), not a nominal "epoch" count.
    batch=64*64
    if block%batch or len(entries)==0:
        raise ValueError("Expected positive length with 4096-aligned blocks")
    n=len(entries)
    depth=entries.shape[1]-2
    unit=1<<15
    labels=np.zeros(unit,dtype=np.float64)
    labels[1:]=-np.log(np.arange(1,unit)/unit)
    rows=[]
    hits=events=0
    total_loss=0.
    for start in range(0,n,block):
        group=entries[start:start+block]
        actual,top=group[:,0],group[:,1]
        if np.any(actual>=1<<depth) or np.any(top>=1<<depth):
            raise ValueError("Out-of-range prediction")
        loss=0.
        for j in range(depth):
            p=group[:,2+j]
            if np.any((p==0)|(p>=unit)):
                raise ValueError("Invalid conditional probability")
            chosen=np.where((actual>>(depth-1-j))&1,unit-p,p)
            loss+=labels[chosen].sum()
        correct=int(np.count_nonzero(actual==top))
        end=start+len(group)
        total_loss+=loss
        hits+=correct
        extra=(min(end,replay)//batch*batch) if end<n else 0
        events+=extra
        rows.append(dict(block=len(rows)+1,start=start,end=end,train_step=math.ceil(end/batch),
                         count=len(group),hits=correct,acc=correct/len(group),
                         loss=loss/len(group),replay_symbols=extra))
    return dict(rows=rows,new_symbols=n,replay_symbols=events,hits=hits,
                loss=total_loss/n,acc=hits/n,estimated_model_bytes=total_loss/(8*math.log(2)))


def replay_metrics(rows, log):
    # Native R lines report mean log loss in bits for equal-size intervals
    # (25 updates, 102,400 tokens), rounded to .001. Do not infer the loss
    # of the unprinted tail of each window.
    observed={}
    for line in log.splitlines():
        fields=line.split()
        if len(fields)==7 and fields[0]=="R" and fields[1].isdigit() and fields[3]=="-":
            observed[int(fields[1])]=float(fields[4])*math.log(2)
    cursor=0
    for row in rows:
        length=row["replay_symbols"]//4096
        steps=range(cursor+25,cursor+length+1,25)
        data=[observed[t] for t in steps if t in observed]
        if data:
            row.update(replay_sample_loss=sum(data)/len(data),replay_sample_symbols=len(data)*102400)
        cursor+=length


def summarize(directory):
    state=json.loads((directory/"complete.json").read_text())
    n=state["online_tokens"]
    profile=state["profile"]
    size=state["symbols"]
    if (state["options"]!=command(profile,size) or state["online_params"]!=parameters(profile,size)
            or inspect(directory,state)!=state["header"]
            or sha256((directory/"output.bin").read_bytes()).hexdigest()!=state["stream_sha256"]):
        raise ValueError("Unconfirmed run or unexpected model settings")
    data=np.memmap(directory/"trace.bin",dtype="<u2",mode="r",offset=12,
                   shape=(n,size.bit_length()+1))
    result=measurements(data,*PROFILES[profile][2:])
    if result["hits"]!=state["online_hits"]:
        raise ValueError("Online top-1 counts differ")
    path=ROOT/"work"/"logs"/"benchmark"/"dense"/state["online_log"]
    if path.exists():
        replay_metrics(result["rows"],path.read_text(errors="replace"))
    result.update(profile=profile,gpu=state["signature"]["gpu"],params=state["online_params"],
                  seconds=state["online_seconds"],source_sha256=state["source_sha256"],
                  source_bytes=state["source_bytes"],peak_MiB=state.get("online_peak_MiB"),
                  new_per_s=n/state["online_seconds"],
                  including_replay_per_s=(n+result["replay_symbols"])/state["online_seconds"],
                  training_MB_s=state["source_bytes"]/1e6/state["online_seconds"])
    return result


def render(result):
    rows=result["rows"]
    chosen=sorted({0,len(rows)//4,len(rows)//2,len(rows)*3//4,len(rows)-1})
    body=[]
    for i in chosen:
        item=rows[i]
        r=item.get("replay_sample_loss")
        cells=(str(item["block"]),f'{item["count"]:,}',f'{item["loss"]:.5f}',f'{item["acc"]:.3%}',
               f'{item["replay_symbols"]:,}',"—" if r is None else f"{r:.5f}")
        body.append("<tr>"+"".join(f"<td>{value}</td>" for value in cells)+"</tr>")
    peak=result["peak_MiB"]
    mem="无采样" if not peak else f"{peak:,.0f} MiB"
    return f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<title>在线训练指标</title><style>body{{font:15px/1.7 system-ui;color:#17314a}}table{{border-collapse:collapse}}
th,td{{text-align:right;border-bottom:1px solid #cfdee5;padding:6px 12px}}th{{background:#e6f2f4}}</style>
<h2>在线训练 · {escape(result["profile"])} · {escape(result["gpu"])}</h2>
<p>新符号 {result["new_symbols"]:,} 个，额外回放 {result["replay_symbols"]:,} 个。
平均损失 {result["loss"]:.5f} nats/新符号，在线首选命中率 {result["acc"]:.3%}。</p>
<p>Transformer {result["params"]:,} 参数，BF16，批量 64，每段 64 个符号。训练进程显存采样峰值 {mem}。
每秒 {result["new_per_s"]:,.1f} 个新符号，计回放后每秒 {result["including_replay_per_s"]:,.1f} 个符号。
按归并文本计 {result["training_MB_s"]:.5f} MB/s。</p>
<table><tr><th>块</th><th>新符号</th><th>loss</th><th>acc</th><th>回放符号</th><th>回放 loss 抽样</th></tr>
{''.join(body)}</table>
<p>每个点对应一个块，横轴表示本块结束时的新符号批次序号。loss 使用熵编码器量化到 15 位的分支概率，求每个新符号的负对数似然并取平均。acc 比较网络自身首选符号和实际符号。回放 loss 由训练日志中每 25 批的平均交叉熵换算成自然对数，末尾未打印的批次不参与抽样。</p>
<p>新符号和回放来自同一份语料，后续预测可使用已还原的前文。这里仅报告训练阶段，完整归档大小及无损结果以独立解码后的报告为准。</p></html>"""


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("trace",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("--publish",action="store_true")
    a=p.parse_args()
    if a.output.suffix!=".json" or a.output.resolve().is_relative_to(a.trace.resolve()):
        p.error("Save a .json report outside the training trace")
    result=summarize(a.trace)
    a.output.parent.mkdir(exist_ok=True,parents=True)
    a.output.write_text(json.dumps(result,indent=2)+"\n")
    html=a.output.with_suffix(".html")
    html.write_text(render(result),encoding="utf-8")
    print(json.dumps({k:v for k,v in result.items() if k!="rows"}),flush=True)
    if a.publish:
        import swanlab
        rid=(a.trace/"run-id.txt").read_text().strip()
        run=swanlab.init(workspace="pang_cream",project="Interesting",id=rid,resume="must",
                         mode="cloud",log_dir="work/logs/swanlab")
        for row in result["rows"]:
            metrics={"train/loss":row["loss"],"train/acc":row["acc"]}
            if "replay_sample_loss" in row:
                metrics["train/replay_loss"]=row["replay_sample_loss"]
            run.log(metrics,step=row["train_step"])
        run.log({"results/训练速度与指标说明":swanlab.Html(html)},step=result["rows"][-1]["train_step"]+1)
        run.finish()


if __name__=="__main__":
    main()
