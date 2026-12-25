"""Connect the research questions with exact measurements and the associated SwanLab records."""
import argparse
import csv
from pathlib import Path

from publication.collect import (BASE, DOUBLE, EXACT, FAST, FIXED, LSTM, OLD, RAW_BYTES, SINGLE,
                                 SIX, SIZE, TRIPLE, read, require, tab)


def build(root, strict=True):
    def table(name):
        with (root/"statistics"/(name+".csv")).open(encoding="utf-8-sig", newline="") as f:
            return list(csv.DictReader(f))

    cloud={x["id"]:x for x in read(root/"reports/swanlab.json")}
    rows=[]
    def add(question,change,finding,corpus,evidence,run_id,measurement=None):
        run=cloud[run_id]
        require(run["state"]=="FINISHED" and (not strict or run["created_cn"]),run_id)
        size=RAW_BYTES if corpus.startswith("A") else SIZE
        pack=speed=None
        if measurement:
            pack=int(measurement.get("archive_bytes") or measurement["total_bytes"])
            speed=float(measurement.get("restore_MB_s") or measurement["decode_MB_s"])
        rows.append(dict(stage=len(rows)+1,question=question,change=change,finding=finding,corpus=corpus,
                         input_bytes=size,total_bytes=pack,ratio=pack/size if pack else None,
                         decode_MB_s=speed,evidence=evidence+".csv",url=run["url"],run_id=run_id,
                         created_cn=run.get("created_cn")))

    raw=table("byte-experiments")
    z,h=raw[:2]
    long=next(x for x in raw if x["steps"]=="60000")
    a="A · 原文目录"
    b="B · 归并单文件"
    side="A · 归并后回填"
    add("模型能把全文背进权重吗？","H32 BiLSTM 根据块号和位置预测字节，用 XOR 差值和 zstd 纠错。",
        f'权重 {int(h["weight_bytes"]):,} B，仍错 {int(h["wrong"]):,} 个字节。整包比原目录 zstd 3 多 '
        f'{int(h["archive_bytes"])-int(z["archive_bytes"]):,} B。',a,"byte-experiments","0sbhxsl3",h)
    add("增加训练量能解决吗？","H256 BiLSTM 训练 60,000 步，检查纠错前预测。",
        f'原始字节命中 {float(long["byte_acc"]):.2%}，仅纠错流就要 {int(long["stream_bytes"]):,} B。',
        a,"byte-experiments","sjfvls4p",long)
    speed=table("inference")
    high=max(speed,key=lambda r:float(r["host_MB_s"]))
    require(high["wrong_bytes"]==h["wrong"] and high["batch"]==h["batch"],"Compare the same inference run")
    add("推理吞吐能代表完整恢复吗？",f'在 4090 测 {len(speed)} 组隐藏维度、批量与精度组合。',
        f'预测回传最高 {float(high["host_MB_s"]):.2f} MB/s。同配置计入纠错、校验与写出后为 '
        f'{float(h["decode_MB_s"]):.2f} MB/s。',a,"inference","cq627kmv")
    characters=table("character-anchors")
    def char(model,epoch):
        return next(x for x in characters if x["model"]==model and int(x["epoch"])==epoch)
    first,final=(char("h64-l1-bi",i) for i in (50,1000))
    add("给上下文，再训练 1,000 轮呢？","给出偶数位，按字符补奇数位。H64 单层 BiLSTM，每卡 batch 1,024。",
        f'阈值 0.10，按所有空位计。第 50 轮 {float(first["all_acc"]):.2%}，第 1,000 轮 '
        f'{float(final["all_acc"]):.2%}，漏字也计错。',a,"character-anchors","k87spbrj",final)
    depth=char("h64-l2-bi",50)
    uni=char("h64-l1-forward",50)
    add("方向和深度有用吗？","保持 H64、锚点、50 轮和阈值不变。归档数据取双向两层。",
        f'单向一层 {float(uni["all_acc"]):.2%}，双向一层 {float(first["all_acc"]):.2%}，'
        f'双向两层 {float(depth["all_acc"]):.2%}。',a,"character-anchors","lmaou8m6",depth)
    slot=char("h64-l2-slot-ceiling",12)
    add("如果给每个位置单独的记忆呢？","给每个待填位置分配可学习的表示，观察记忆成本。",
        f'{int(slot["matched"]):,} 个空位全中，权重 {int(slot["weight_bytes"]):,} B。整包比原文大 '
        f'{int(slot["archive_bytes"])-RAW_BYTES:,} B。',a,"character-anchors","82vpfcie",slot)
    paired=next(r for r in table("separator-pairs") if r["epoch"]=="50" and float(r["threshold"])==0)
    add("标点和空白干扰了多少？","把连续标点和空白合为一位，只对照两版都待填的相同正文字符。",
        f'{int(paired["positions"]):,} 个配对位置的命中率从 {float(paired["raw_paired"]):.2%} 到 '
        f'{float(paired["normalized_paired"]):.2%}。',side,"separator-pairs","th9v6mbe")
    tests=table("architectures")
    small={r["batch"]:r for r in tests if r["epoch"]=="100" and r["group"]=="small-batch"}
    add("减小 batch 呢？","用同一归并任务分别跑 100 轮。归档数据取每卡 batch 32、输出阈值 0.10。",
        f'强制填满时，每卡 batch 64 为 {float(small["64"]["full_acc"]):.2%}，'
        f'batch 32 为 {float(small["32"]["full_acc"]):.2%}。',side,"architectures","csb6f4ga",small["32"])
    cond=next(r for r in tests if r["model"]=="条件头 Transformer" and r["epoch"]=="50")
    add("换成带条件输出的 Transformer 呢？","每卡 batch 512，50 轮。预测按归并文本评估，归档按阈值 0.10 编码。",
        f'强制填满时命中 {float(cond["full_acc"]):.2%}。为恢复原目录，整包包含 '
        f'{int(cond["sidecar_bytes"]):,} B 的分隔符和边界等附加数据。',side,"architectures","9arvc26l",cond)
    ladder={r["name"]:r for r in table("comparison")}

    def result(name,question,change,detail):
        if not strict and name not in ladder:
            return
        r=ladder[name]
        add(question,change,detail(r),b,"comparison",r["url"].rsplit("/",1)[-1],r)

    result(EXACT,"只还原归并文本能全中吗？","舍弃原分隔符写法。保留偶数位，让 24 个双向 GRU 专家分工。",
           lambda r:f'奇数位条件命中 {float(r["conditional_acc"]):.2%}，仅两套量化网络就要 {int(r["weights"]):,} B。')
    result(FAST,"能兼顾速度和高命中吗？","GRU 编低位，双向 LSTM 猜高位，INT6 存储。",
           lambda r:f'给定低 11 位后命中 {float(r["conditional_acc"]):.4%}，4090 上完整恢复只需 '
                    f'{float(r["decode_s"]):.2f} 秒。')
    result(FIXED,"提示和纠错谁更占空间？","混合量化 BiLSTM 预测高位，CPU 上下文模型编码低位。",
           lambda r:f'提示占整包 {int(r["main"])/int(r["total_bytes"]):.2%}。仅选同组最高频字就命中 96.0737%，'
                    f'模型命中 {float(r["conditional_acc"]):.4%}。')
    result(OLD,"直接给基础字编码呢？","按基础字和字形拆分，CPU 两端同步学习概率。第一轮收尾。",
           lambda r:f'相对同目标 zstd 22 节省 {float(r["saved_zstd"]):.2%}。不随归档发送在线模型末态。')
    for name,question,change in (
            ("r2-score12-m27","保留内容还能缩小吗？","第二轮比较词向量、缓存、上下文延续等方案，加入可靠性估计。"),
            (LSTM,"CPU 上再引入 LSTM 呢？","一套基础字编号，在线 LSTM 结合多个上下文。"),
            (DOUBLE,"两套编号能互补吗？","用两种词表排列预测同一段文字，混合两套概率。"),
            (SIX,"六套编号能再降多少？","采用六种排列，同时改变文章重排、前馈层和内存配置。"),
            (SINGLE,"Transformer 能换回多少空间？","一张 A5000 训练十层网络，最多回放六块历史。")):
        result(name,question,change,lambda r:f'相对第一轮归档少 {int(ladder[OLD]["total_bytes"])-int(r["total_bytes"]):,} B，'
               f'每个归并字符 {float(r["bpc"]):.4f} 位，完整恢复耗时 {float(r["decode_s"])/3600:.2f} 小时。')
    if strict:
        require(rows[-1]["run_id"]==ladder[SINGLE]["url"].rsplit("/",1)[-1],"Missing final stage")
    out=root/"statistics"
    tab(out/"timeline.csv",rows)
    info=read(out/"summary.json")
    leader=ladder[info["best"]]
    body=["# 从背字节到直接编码，实验历程与证据","",
          f'最小原生归档 [{info["best"]}]({leader["url"]}) 为 **{info["best_bytes"]:,} B**，'
          f'同一文件的 zstd 22 为 {int(ladder[BASE]["total_bytes"]):,} B。'
          "归并单文件的无损目标与早期原目录实验不同，两阶段的归档大小不能直接相减来计算压缩收益。","",
          "按研究问题排列。A 是 11,693 篇原文的目录，B 是归并后的单文件。"
          "时间取 SwanLab 记录创建时间，按北京时间显示。部分是事后上传的汇总或恢复结果，训练耗时以报告为准。"
          "两条提前结束的字节长训记录未列入完成态索引，最后有全文验证的字节模型长训为 100 轮。"
          "跑完 1,000 轮的是字符模型。","",
          "[原始数据表](timeline.csv) · [统计工作簿](实验统计.xlsx) · [带图文章](../article/index.html)",""]
    for row in rows:
        size="" if not row["total_bytes"] else (
            f'完整归档 **{row["total_bytes"]:,} B**，占目标 {row["ratio"]:.2%}，完整恢复 {row["decode_MB_s"]:.6g} MB/s。')
        body.extend([f'## {row["stage"]:02d}　{row["question"]}',"",row["change"]+row["finding"]+size,"",
                     f'{row["corpus"]}　·　[数据表]({row["evidence"]})　·　'
                     f'[SwanLab {row["run_id"]}]({row["url"]})　·　{row["created_cn"]}',""])
    body.extend(["## 停止记录","", "三路模型训练已完成。合并候选为 18,716,967 B，全文恢复中止，未计入排名。未导出在线末态权重。",""])
    (out/"历程.md").write_text("\n".join(body),encoding="utf-8")
    print(len(rows),"research milestones")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("delivery",type=Path,nargs="?",default=Path("work/delivery/round2"))
    p.add_argument("--draft",action="store_true")
    args=p.parse_args()
    build(args.delivery,not args.draft)
