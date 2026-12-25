"""Generate the final research report, model addendum, repository introduction and bundle README."""
import argparse
from pathlib import Path

from publication.article import duration, index, measure, table
from publication.collect import (BASE, CHARS, DOUBLE, EXACT, FAST, FIXED, GOAL, LSTM, OLD, PROFILES,
                                 SINGLE, SIX, SIZE, TARGET, TRIPLE, read, require)
from publication.figures import csv_rows, distinct

SEGMENTS = {
    "tokens":"基础字符号、选择先验与熵编码状态", "variants":"字形决策", "style":"字形分组和提示",
    "tree_map":"额外编号的映射", "lane_starts":"并行片段起始标记", "vocab":"词表",
    "order":"篇章长度与排列索引", "manifest":"文件清单和摘要", "header":"容器头及配置",
}
ACTIONS = {DOUBLE:"decode-dual", SIX:"decode-six", SINGLE:"decode-single",
           TRIPLE:"decode-triple", BASE:"decode-zstd"}
PARAMS = [
    ("code11-h96",FIXED,""), ("b11-long-h256",FAST,"stream_"),
    ("projection24-e112-d64-v2",EXACT,""), ("anchors11-h192",EXACT,"stream_"),
]
ANCHOR = "## 三路快照的实测大小"


def val(v,fmt=",.1f"):
    return format(float(v),fmt) if v not in ("",None) else "—"


def link(r, key="name"):
    return f'[{r[key]}]({r["url"]})' if r["url"] else r[key]


def build(root, final=False):
    stats=read(root/"statistics/summary.json")
    assets=read(root/"statistics/assets.json")
    selected=index(root,"comparison")
    all_rows=index(root,"all-archives")
    training=index(root,"online-summary")
    packages=index(root,"deployments")
    top=stats["best"]
    cpu=stats["best_cpu"]
    winner=selected[top]
    if final:
        require(stats["overview"] and {DOUBLE,SINGLE,SIX}.issubset(selected)
                and assets["online_files"]==0 and top==SINGLE and TRIPLE not in selected, "Final archive verification pending")
    def report(name):
        return read(root/"reports/normalized"/f"{name}.json")
    header=winner["url"]
    smallest=measure(winner)
    base=measure(selected[BASE])
    prev=measure(selected[OLD])
    named = [BASE,FAST,FIXED,EXACT,OLD,"r2-fields12-m28","r2-score12-m27",LSTM,DOUBLE,SIX,SINGLE,TRIPLE,top]
    reps = distinct(named, selected)
    data = report(top)
    e, d = data["encode"], data["decode"]
    require(e["segments"]["tokens"]==int(winner["main"]) and set(e["segments"]).issubset(SEGMENTS),top)
    budget = table(["内容","字节","占归档"],
                   [(SEGMENTS[key],f"{value:,}",f"{value/smallest:.3%}") for key,value in e["segments"].items()]
                   + [("合计",f"{smallest:,}","100%")])
    speed = table(["实验与 SwanLab","归档 B","占目标","位 / 字符","编码 MB/s","解码 MB/s","含启动解码 MB/s","完整解码时间"],
        [(link(r),f"{measure(r):,}",val(r["ratio"],".3%"),val(r["bpc"],".4f"),
          val(r["wall_encode_MB_s"],".6g"),val(r["decode_MB_s"],".6g"),
          val(r["startup_decode_MB_s"],".6g"),duration(r["decode_s"])) for r in map(selected.get,reps)])
    packaged = sorted(packages.values(),key=lambda x:int(x["deployment_bytes"]))
    bundle = table(["归档","独立解码包","程序包 B","两文件合计 B","合计占目标"],
         [(r["name"],r["decoder_package"],f'{int(r["decoder_bytes"]):,}',f'{int(r["deployment_bytes"]):,}',
           val(r["deployment_ratio"],".3%")) for r in packaged],left=(0,1))
    best_deploy=packaged[0]
    cpu_rows = []
    for key in reversed(list(selected)):
        if key not in training:
            continue
        r,t=selected[key],training[key]
        cpu_rows.append((link(r),f'{int(r["cpu_slots"]):,}',val(t["acc"],".4%"),val(r["form_acc"],".4%"),
                         val(t["symbols_s"],",.0f"),val(r["decode_single_process_MiB"]),val(r["rss_MiB"])))
    cpus=table(["CPU 在线模型","浮点系数槽","首套编号贪心命中","给定基础字的字形命中",
                "新符号 / 秒","最大单进程 RSS MiB","解码进程树 RSS MiB"],cpu_rows)
    fixed=[]
    for key,method,pref in PARAMS:
        r=all_rows[method]
        train=report(method)["encode"][pref+"train"]
        n=train.get("initial_seconds",0.)+train["seconds"]+train.get("refinement",{}).get("seconds",0.)
        fixed.append((key,f'{int(r[pref+"params"]):,}',r[pref+"epochs"],val(n,".2f"),
                      val(r[pref+"train_MB_s"],".4f"),val(r[pref+"train_MiB"]),
                      f'{int(r[pref+"weights_B"]):,}'))
    fixed_table=table(["固定网络","参数","轮数","训练秒","训练 MB/s","训练峰值 MiB","归档内权重 B"],fixed)
    fm=selected[FAST]
    fx=selected[FIXED]
    gpu_section=weight_note=""
    if SINGLE in selected and set(PROFILES).issubset(training):
        r1=selected[SINGLE]
        dec_peaks=[None,r1["gpu_max_MiB"],None]
        trs=[]
        for i,k in enumerate(PROFILES):
            m=training[k]
            url=next(x["url"] for x in csv_rows(root,"swanlab") if x["id"]==PROFILES[k])
            layer=[16,10,12][i]
            trs.append((f'[{k}]({url})',m["gpu"].replace("NVIDIA ",""),layer,f'{int(m["params"]):,}',
                       val(m["acc"],".4%"),val(m["loss"],".5f"),val(m["symbols_s"]),val(m["total_symbols_s"]),
                       val(m["MB_s"],".6f"),val(m["peak_MiB"]),val(dec_peaks[i])))
        nets=table(["在线训练记录","GPU","层","参数","首选命中","新符号 NLL","新符号 / 秒","含回放符号 / 秒",
                    "MB/s","训练峰值 MiB","单卡解码峰值 MiB"],trs,left=(0,1))
        gpu_section=f"""
## 在线 Transformer 实验

{nets}

三路训练均完成。每路对 39,731,418 个新符号计算首选命中率，每次更新 64 × 64 个符号，块长 393,216。损失按量化到 15 位的条件概率统计，以自然对数计。回放窗口依次为 14、6、12 块。训练速度包含回放，峰值来自 NVML 进程采样。单卡版使用第二行的 A5000，推理与恢复也在同型号卡上进行。

最小已验收归档没有随包权重。{int(r1["neural_params"]):,} 个 Transformer 参数与 {int(r1["cpu_slots"]):,} 个 CPU 系数槽从初态在线更新。编码 {val(r1["wall_encode_MB_s"],".6f")} MB/s，累计时间口径 {val(r1["cumulative_encode_MB_s"],".6f")} MB/s。编码时有 {int(r1["temporary_bytes"]):,} B 临时概率轨迹，解码不读取。解码进程树峰值 {val(r1["rss_MiB"])} MiB。

三卡候选 18,716,967 B 的恢复在约 81% 处停止，未完成全文校验，排除在排名、交付归档和吞吐统计之外。未导出在线模型末态。资料包中的权重属于四个已检查的固定网络。
"""
    zrows=[x for x in csv_rows(root,"outer-zstd") if x["name"]==top]
    trends="、".join(f'{t["level"]} 级 {int(t["delta"]):+,} B' for t in zrows)
    outer=(f"对最小归档再加 zstd 帧时的字节变化依次为 {trends}。" if zrows else "")
    groups=table(["符号类别","归并码点数","主流模型位 / 码点","理想码长 MB"],
        [(dict(han="汉字",marker="占位符",ascii_digits="ASCII 数字",ascii_letters="ASCII 字母",other="其他").get(k,k),
          f'{v["chars"]:,}',f'{v["bits_per_char"]:.4f}',f'{v["model_bits"]/8e6:.5f}')
         for k,v in e["bit_budget"]["groups"].items()])
    heading=(f"在同一份 {SIZE:,} 字节的归并文本上，最小归档为 {link(winner)}，"
             f"**{smallest:,} B**，占目标 {smallest/SIZE:.4%}，比 zstd 22 的 {base:,} B 小 {1-smallest/base:.2%}。"
             f"相对第一轮减少 {prev-smallest:,} B（{1-smallest/prev:.2%}）。"
             f"完整恢复 {val(winner['decode_MB_s'],'.6g')} MB/s，用时 {duration(winner['decode_s'])}。"
             f"**5 MB 未达到**，还差 {smallest-GOAL:,} B。")
    checks=f"""本轮无损范围为单个 `wiki30m.txt`，共 {CHARS:,} 个 Unicode 码点、30,000,177 个汉字。连续空白、换行与 Unicode P 类标点已归并为 U+001E。原分隔符写法已舍弃。训练、调参与验收覆盖同一份文本，没有独立留出集。所有入表结果均由新进程完整恢复并执行外部逐字节比较及 SHA-256 校验。输出文件 SHA-256 为 `{TARGET}`。"""
    results=f"""# 第二轮实验结果与收尾记录

{heading}

{checks}

[最小归档 SwanLab]({header}) · [第一轮结果](NORMALIZED_RESULTS.md) · [数据来源](DATASET.md) · [模型卡](WEIGHTS.md) · [复现](publication/README.md)

## 三种使用选择

- 若只按归档文件大小排序，选 `{top}`。最小 CPU 归档是 {link(selected[cpu])}，大小 {measure(selected[cpu]):,} B。
- 若同时传输独立程序，在逐一验证过解码包的配置中，`{best_deploy["name"]}` 的归档加程序合计最小，为 {int(best_deploy["deployment_bytes"]):,} B。不同程序的通用程度与依赖不同。
- 若希望在几秒内复原，zstd 22 用时 {duration(selected[BASE]["decode_s"])}。双网络 {link(fm)} 用时 {duration(fm["decode_s"])}，比 zstd 22 节省 {1-measure(fm)/base:.2%} 的归档空间，要求匹配的 4090 与 PyTorch 环境。

## 同一文件的基准结果

{speed}

表中 MB 按 1,000,000 字节计算。编码列从目标文件开始，已训练好的固定网络单列训练成本。在线 GPU 版的编码计入全部在线训练和重叠计算，原记录缺少起始时间时通过两份互相核对的文件时间估计。累计各路耗时的速率另列。完整解码计入读档、模型初始化或重建、概率解码、还原、内部校验及写出。Python 启动与单独测量的模块导入计入“含启动”列，外部逐字节复核另计。zstd 与 24 专家版取三次中位数，其余表中长任务各一次。部分实验同时运行，吞吐反映实际负载。

归并目标的统计目录保留 {stats["records"]} 份已验收报告，累计 {stats["recovery_trials"]} 次完整恢复，含重复基准和同一模型的不同部署设置。`statistics/all-archives.csv` 为完整记录。`comparison.csv` 选取 {len(selected)} 个代表配置，另列主码流、权重、纠错等字节及部署 SHA-256。早期未复核档案文件的哈希字段留空。样例位于 `statistics/samples.csv`，共 {stats["sample_pairs"]} 组，每个提供预览的方案六段。

## 最小归档的全部开销

归档 SHA-256 为 `{winner["archive_sha256"]}`。

{budget}

{groups}

分组位数来自实际编码分支的概率，未计头、状态、取整和字形等额外数据。实际完整归档为 {8*smallest/CHARS:.4f} 位 / 字符，5,000,000 字节要求 {8*GOAL/CHARS:.4f} 位 / 字符。这些是本语料和本次实现的观察值，不是理论界限。{outer}已验证的快速双网络外层 zstd 22 另省 79 B，最终 25,070,416 B。主表统一比较原生 BRG 容器。

## 计入实测解码器

{bundle}

每项解码包的成员与全文验收时的清单逐一绑定，包含相应的 C++ 源码或 NNCP 后端与 LibNC。运行环境、编译产物和硬件另备。zstd 行使用相同容器和附带的通用 CPU 程序，单独的 zstd 帧为 32,071,054 B。研究权重、训练轨迹和数据集副本都不参与独立解码。

## CPU 在线模型

{cpus}

系数槽含分配后可能未访问的权重，未把计数缓存和优化器状态算作模型参数。GPU 显存为零。学习和编码一起执行。贪心命中逐位选择概率较大的分支，平局向左。长尾 ID 由两个符号表示。字形命中以已解出的基础字为前提。单进程峰值来自 GNU time，进程树 RSS 由运行中每 0.5 秒采样相加，可能重复统计共享页。未采样的字段以横线表示。多词表版应按进程树和额外内存余量准备机器。

单词表使用 `skip` 编号和在线 LSTM，双词表加入 `cluster` 排列。六词表改用三元组重排，启用六套在线 LSTM 和 256 维前馈层，单表内存参数降至 28。两种多词表版本把完整排列映射和分组选取概率写入归档，解码通过 bits-back rANS 恢复选择信息。单词表早期损失由流长度增量估计，双词表由首路实际路径复算，六词表按训练的条件概率精确累加。均以 nats / 新符号计。
{gpu_section}
## 有外置研究权重的固定网络

{fixed_table}

表内训练速率按各自原始训练文本字节数乘累计轮数除以总时间。24 专家从基础训练追加地址投影拟合，列入训练时间。固定网络训练为 FP16 混合精度，研究参数为 FP32。显存为 PyTorch 峰值分配。上表 `code11-h96` 取混合量化方案，INT6 版本在快速双网络中占 381,723 B。

- {link(fx)} 的低 11 位提示主流 {int(fx["main"]):,} B，量化模型 298,970 B，高位纠错 130,574 B，其余 342,732 B。已知提示时命中 {val(fx["conditional_acc"],".4%")}，纠错前错 215,808 个字符。仅选同组最高频字符就能命中 96.0737%。
- {link(fm)} 保留两套模型共 {int(fm["weights"]):,} B，提示主流 {int(fm["main"]):,} B，纠错 84,542 B。条件命中 {val(fm["conditional_acc"],".4%")}。4090 预测与概率解码阶段 {val(all_rows[FAST]["inference_MB_s"],".2f")} MB/s，完整恢复 {val(fm["decode_MB_s"],".3f")} MB/s，峰值 {val(fm["gpu_max_MiB"])} MiB。
- {link(selected[EXACT])} 给出偶数位锚点，19,815,348 个奇数位全部直接命中。归档仍有 {measure(selected[EXACT]):,} B。命中率不代表总码长，也不能代替逐字节校验。

## 复盘入口

[原始字节模型](RESULTS.md) · [推理精度与批量](INFERENCE_RESULTS.md) · [长训](OVERFIT_RESULTS.md) · [字符锚点](CONTEXT_RESULTS.md) · [容量](CAPACITY_RESULTS.md) · [架构与分隔符](ARCHITECTURE_RESULTS.md)

实验使用 AMD EPYC 7A23、两张经 NVLink 连接的 RTX A5000 与一张 RTX 4090。早期双卡训练用 DDP，后期三路在线 Transformer 各自更新，不能把三路实验当作单模型的数据并行加速测试。不同硬件和库版本可能产生不同概率序列。请使用对应归档及其匹配解码器。实验只讨论可逆表示，不提供保密性。
"""
    if not final:
        print("Draft report rendered",len(results),"characters")
        return
    Path("ROUND2_RESULTS.md").write_text(results,encoding="utf-8")
    (root/"weights/README.md").write_text(Path("WEIGHTS.md").read_text(),encoding="utf-8")
    home=Path("README.md")
    suffix=home.read_text().split("## 先在 CPU 跑通",1)[1]
    home.write_text(f"""# 中文文本的可逆压缩实验

{heading}

{checks}

[第二轮实测](ROUND2_RESULTS.md) · [最佳 SwanLab 实验]({header}) · [数据卡](DATASET.md) · [权重与训练记录](WEIGHTS.md) · [运行方法](publication/README.md) · [第三方说明](THIRD_PARTY.md)

## 从资料包完整恢复

源码与大文件分开存放。资料包的 `index.html` 可离线查看统计、知乎稿、六段对照和各方案的权重。源码包中 `work/` 下面的路径指向本地运行产物。先把 `DELIVERY` 设置为资料包的绝对路径。已有配套包时，无需语料与外部模型就能解码。

```bash
export DELIVERY="$PWD/work/delivery/round2"
(cd "$DELIVERY" && sha256sum --quiet -c SHA256SUMS)
python -m pip install numpy zstandard
bash publication/reproduce.sh decode-zstd
# 在满足实测环境条件的机器上执行最小版本
bash publication/reproduce.sh {ACTIONS[top]}
```

最小版本需要匹配的运行环境，复现前请查阅[环境与硬件要求](publication/README.md)。如需对已经解出的文件额外做外部逐字节比较，可在解码前执行 `bash publication/reproduce.sh inputs` 生成目标文件。最小 CPU 版为 {link(selected[cpu])}。快速双网络版 {link(fm)} 为 {measure(fm):,} B，完整恢复 {val(fm["decode_MB_s"],".3f")} MB/s。它与最小归档采用不同部署方案。

[训练与基准命令](RUNBOOK.md) · [原始字节双卡训练](BYTE_EXPERIMENTS.md) · [架构对照](ARCHITECTURE_RESULTS.md) · [第一轮](NORMALIZED_RESULTS.md) · [工作目录](work/README.md)

## 先在 CPU 跑通"""+suffix,encoding="utf-8")
    quick_list=table(["范围","归档或运行链接","归档 B","完整解码 MB/s"],
        [(desc,link(selected[k]),f"{measure(selected[k]):,}",val(selected[k]["decode_MB_s"],".6g"))
         for desc,k in (("最小文件",top),("纯 CPU 最小文件",cpu),("低位提示 BiLSTM",FIXED),
                         ("快速双网络",FAST),("给出偶数位后奇数位全中",EXACT),("zstd 22",BASE))],left=(0,1))
    (root/"README.md").write_text(f"""# 中文文本压缩实验资料

先打开 [本地索引](index.html)。[实验历程](statistics/历程.md) · [知乎初稿](article/index.html) · [Markdown](article/知乎草稿.md) · [统计工作簿](statistics/实验统计.xlsx) · [最佳 SwanLab 实验]({header})

{heading}

{checks}

{quick_list}

## 目录

- `article/` 包含知乎稿、离线阅读页、封面和五张 PNG。阅读页可以切换真实阈值，查看已输出准确率和全部命中率的区别。
- `statistics/` 含 {stats["records"]} 份归并目标报告的汇总表、早期原目录数据、训练曲线、{stats["sample_pairs"]} 条样例和 SwanLab 核对记录。见[统计说明](statistics/README.md)。
- `reports/` 保留 JSON、代表性实验的独立静态报告、六段对照和外层压缩结果。未附控制台日志和登录资料。
- `archives/` 收录九份已验证原生归档。`runtime/` 收录三份按原验收清单核对的解码包，另有单独的 GPU 编码器运行库。
- `weights/` 下有四份固定网络 SafeTensors，合计 {assets["safetensors_bytes"]:,} B。见[模型卡](weights/README.md)。最佳单卡归档不需要外置权重。三卡版恢复在约 81% 时停止，未完成全文验收，未导出在线末态。
- `dataset/` 有目标文件传输包、字符词表、逐篇 Wikipedia 出处和贡献者历史链接。见[数据卡](dataset/README.md)。
- `source/github/` 为可整理提交的源码目录。`source/source.tar.xz` 含同一份源码与内部 SHA-256 清单。[复现命令](source/github/publication/README.md) · [实测细节](source/github/ROUND2_RESULTS.md)。
- [发布前核对](发布前核对.md) 说明如何分开处理代码、权重、文字许可和项目可见性。目前未推送到 GitHub 或知乎。

## 快速校验

在资料包根目录运行。独立程序只适用于可信文件。以下两条恢复命令分别测试 zstd 和最小归档。后者需要 [复现说明](source/github/publication/README.md) 中的硬件和运行环境。

```bash
sha256sum --quiet -c SHA256SUMS
export DELIVERY="$PWD"
scratch=$(mktemp -d)
tar -xJf "$DELIVERY/source/source.tar.xz" -C "$scratch"
cd "$scratch/bilstm-byte-codec"
sha256sum --quiet -c SHA256SUMS
python -m pip install numpy zstandard
bash publication/reproduce.sh inputs
bash publication/reproduce.sh decode-zstd
bash publication/reproduce.sh {ACTIONS[top]}
```

`inputs` 生成用于外部核对的文件和篇章边界，解码程序本身不读取这些文件。仅需直接解码时，可单独解开对应解码包，按包内 README 操作。所有体积均按文件实际字节统计。归档不提供密码学保密性。
""",encoding="utf-8")
    print("Final documentation updated",top,cpu,smallest)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("delivery",type=Path,nargs="?",default=Path("work/delivery/round2"))
    p.add_argument("--update-source",action="store_true",help="write final documentation after verification")
    args=p.parse_args()
    build(args.delivery,args.update_source)
