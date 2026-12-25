"""Generate the Chinese article and an offline reader from the checked publication tables."""
import argparse
import csv
from html import escape
import json
from pathlib import Path
import re

import markdown

from publication.collect import (BASE, CHARS, DOUBLE, EXACT, FAST, FIXED, GOAL, LSTM, OLD, PROFILES,
                                 SINGLE, SIX, SIZE, TARGET, TRIPLE, read, require)
from publication.figures import csv_rows, distinct, number

TITLE = "把 3,000 万汉字交给神经网络，命中率超过 99%，为什么还压不进 5 MB？"


def duration(value):
    s = float(value)
    return f"{s:.2f} 秒" if s<60 else f"{s/60:.1f} 分钟" if s<3600 else f"{s/3600:.2f} 小时"


def index(folder, name, key="name"):
    return {r[key]:r for r in csv_rows(folder,name)}


def measure(row):
    return int(row["total_bytes"])


def table(headers, rows, left=(0,)):
    def line(r):
        require(len(r)==len(headers), "Markdown table size mismatch")
        return "| " + " | ".join(str(x) for x in r) + " |"
    return "\n".join([line(headers),line(["---" if i in left else "---:" for i in range(len(headers))]),
                      *(line(row) for row in rows)])


def threshold_data(root):
    group = [t for t in csv_rows(root,"thresholds") if t["group"]=="all"]
    return {float(t["threshold"]):t for t in group}


def draft(root, strict=True):
    meta = read(root/"statistics/summary.json")
    data = read(root/"dataset/provenance.json")
    assets = read(root/"statistics/assets.json")
    rows = index(root,"comparison")
    cloud = index(root,"swanlab","id")
    summary = index(root,"online-summary")
    deploy = index(root,"deployments")
    top = meta["best"]
    best = rows[top]
    smallest, prev, base = map(measure,(best,rows[OLD],rows[BASE]))
    summary_url = meta.get("overview") or best["url"]
    require(meta["target_sha256"] == TARGET == data["target_sha256"]
            and meta["best_bytes"] == smallest == min(map(measure,rows.values()))
            and meta["baseline_bytes"] == base, "Unchecked comparison")
    if strict:
        require(meta["overview"] and {SINGLE,DOUBLE,SIX}.issubset(rows)
                and assets["online_files"]==0 and top==SINGLE and top in deploy, "Waiting for final verification")
    def run_link(rid):
        return cloud[rid]["url"]
    def result(name):
        return read(root/"reports/normalized"/(name+".json"))
    def historical(name):
        return read(root/"reports/history"/name)
    source = historical("roundtrip/large-final-d4096.json")["runs"]["xor"]
    raw_zstd = historical("roundtrip/large-final-d2048.json")["runs"]["zstd"]
    longer = historical("overfit/step60000.json")["runs"]["xor"]
    raw_size = int(data["source_bytes"])
    nll = [x for x in csv_rows(root,"bit-budget") if x["name"]==top]
    han = next(r for r in nll if r["group"]=="han")
    marker = next(r for r in nll if r["group"]=="marker")
    require(int(han["chars"])==30000177 and int(marker["chars"])==4406432 and
            sum(int(x["chars"]) for x in nll)==CHARS, "Incomplete bit budget")
    with (root/"dataset/tokenizer/vocab.tsv").open(encoding="utf-8") as stream:
        vocab = list(csv.DictReader(stream,delimiter="\t",quoting=csv.QUOTE_NONE))
    base_acc = sum(int(v["count"]) for v in vocab[:2048])/CHARS
    require(abs(base_acc-result("prior11-s10-b1024-cache")["encode"]["accuracy"])<1e-12,
            "Low-code prior differs from the independent frequency count")
    examples = [r for r in csv_rows(root,"samples") if r["name"]==FIXED]
    ex = next(r for r in examples if "癸辛雜識" in r["original"] and "癸鋪雜識" in r["predicted"])
    require(ex["original"]==ex["restored"] and
            ex["original"].replace("〈分隔〉","｜").index("癸辛雜識")+int(ex["offset"])+1==726,
            "Wrong example")
    fix = result(FIXED)["encode"]
    fast = result(FAST)["encode"]
    precise = result(EXACT)["encode"]
    pieces = fix["segments"]
    hints = pieces["hints"]
    qb, eb = pieces["weights"],pieces["edits"]
    rest = fix["archive_bytes"]-hints-qb-eb
    capacities = csv_rows(root,"character-anchors")
    slot = next(x for x in capacities if x["model"]=="h64-l2-slot-ceiling")
    hist = {int(x["epoch"]):x for x in capacities if x["model"]=="h64-l1-bi"}
    paired = next(x for x in csv_rows(root,"separator-pairs") if x["epoch"]=="50" and float(x["threshold"])==0)
    architectures = csv_rows(root,"architectures")
    large = {x["model"]:x for x in architectures if x["epoch"]=="50" and x["group"]=="parallel-models"}
    small = {x["batch"]:x for x in architectures if x["epoch"]=="100" and x["group"]=="small-batch"}
    curves = threshold_data(root)
    side = int(large["BiLSTM"]["sidecar_bytes"])
    fastest = max(csv_rows(root,"inference"),key=lambda x:float(x["host_MB_s"]))
    require(fastest["hidden"]=="32" and int(fastest["wrong_bytes"])==source["wrong_bytes"], "Wrong raw model")
    outside = csv_rows(root,"outer-zstd")
    fast_wrap = next(t for t in outside if t["name"]==FAST and t["verified"]=="True")
    top_trials = [int(t["delta"]) for t in outside if t["name"]==top]
    target_saving = ""
    if top_trials:
        delta = min(top_trials)
        effect = f"增加了 {delta:,} 字节" if delta>0 else f"减少了 {-delta:,} 字节" if delta<0 else "大小没有变化"
        target_saving = (f"本轮最小归档也试了 zstd 的 1、3、9、16、19、22 六档，取六者中最短的结果，文件{effect}。"
                         "这六次核对了外层解压能否原样取回已验收的归档，主表统一列原生归档大小。")
    def mb(x):
        return f"{int(x)/1e6:.3f}"
    def acc(row, field="all_acc"):
        return f"{float(row[field]):.2%}"

    deployments = ""
    if top in deploy:
        d = deploy[top]
        deployments = (f"把本轮最小文件和实测解码包一起交给另一台机器，要传 {smallest:,} + "
                       f"{int(d['decoder_bytes']):,} = **{int(d['deployment_bytes']):,} 字节**。"
                       "这里仍需另装操作系统、编译器和相应的运行库。")
        best_pack = min(deploy.values(),key=lambda r:int(r["deployment_bytes"]))
        if best_pack["name"]!=top:
            deployments += (f"在附了独立解码包的配置中，按两文件合计排序，"
                            f"{rows[best_pack['name']]['label']}更小，共 {int(best_pack['deployment_bytes']):,} 字节。")
    if strict:
        require(not top_trials and TRIPLE not in rows, "Unexpected unverified result")
    main = int(best["main"])
    lines = []
    for k in distinct([BASE,EXACT,FAST,FIXED,OLD,LSTM,DOUBLE,SIX,SINGLE,TRIPLE,top],rows):
        row=rows[k]
        lines.append((row["label"], f"{measure(row):,}", f"{float(row['bpc']):.3f}",
                      duration(row["decode_s"])))
    comparison = table(["方法","完整归档 B","位 / 字符","恢复用时"],lines)
    sweep = table(["阈值","覆盖率","已输出命中率","全部命中率"],
                  [(f"{t:.1f}",acc(curves[t],"coverage"),acc(curves[t],"emitted_acc"),acc(curves[t]))
                   for t in (0.,.1,.6,.9)])
    layout = table(["带低位提示的 BiLSTM","字节","占比"],
                   [(s,f"{n:,}", f"{n/fix['archive_bytes']:.2%}") for s,n in
                    (("低位提示的主码流",hints),("双向网络量化权重",qb),("高位纠错流",eb),
                     ("字形、词表、顺序和文件头等",rest),("整包",fix["archive_bytes"]))])
    online = ""
    if set(PROFILES).issubset(summary) and SINGLE in rows:
        gps = [summary[k] for k in PROFILES]
        profiles = table(["显卡与回放窗口","网络参数","新符号首选命中率","新符号 / 秒"],
                     [(label,f"{int(r['params']):,}",acc(r,"acc"),f"{float(r['symbols_s']):,.0f}")
                      for r,label in zip(gps,["4090，14 块","A5000，6 块","A5000，12 块"],strict=True)])
        online = f"""
## 三张显卡花在了哪里

两张 A5000 和一张 4090 各跑一个 Transformer。每路都要处理 39,731,418 个新符号。新块出现前，我们还会拿已经解出的数据做回放训练。三路用不同宽度、层数与回放窗口，第三路也换了一套编号。

{profiles}

![图 5　在线训练连续五块的加权平均损失与首选命中率](images/05-online.png)

这里的准确率指网络给下一个编码符号的首选。遇到长尾字，一个字会拆成两个符号。训练时只统计新符号，回放不重复计入分母。这个数不能和“已经知道低 11 位”时的字符命中率直接比较。

通过全文验收的最小版本只使用了表中第二路，搭配 CPU 上下文模型。恢复时从固定初态重新学习，85,518,208 个网络参数在计算过程中逐步更新，归档内的模型权重为 0 字节。代价是恢复要花 {duration(rows[SINGLE]["decode_s"])}。

我们还做了三路合并，得到 18,716,967 字节的候选文件。收尾时停止了这份文件的恢复，没有完成逐字节比较与 SHA-256 验收，所以没有将它列入压缩成绩。没有导出在线模型的末态快照。
"""
    article = f"""# {TITLE}

中文维基百科《数学》里有个书名叫《癸辛雜識》。我们的双向 LSTM 把它猜成了《癸鋪雜識》。打开解压后的文件，“鋪”又变回了“辛”。

第一次看实验面板时，我们也被这三行字绕住了。既然解压出来一个字都没错，为什么模型命中率这么低？后来把命中率推到 99% 以上，文件怎么还这么大？

我们最后把 **{SIZE:,} 字节**的归并文本压到了 **{smallest:,} 字节**。这一轮最小的是 {best["label"]}，比同一文件的 zstd 22 归档小 {1-smallest/base:.2%}。它完整恢复一次花了 **{duration(best["decode_s"])}**，zstd 只要 {duration(rows[BASE]["decode_s"])}。5 MB 的目标没有达到。

![图 1　计入每一部分后，归档到底有多大](images/01-archive-size.png)

## 我们到底压了什么

数据来自 [Hugging Face 上的中文维基百科]({data["card_url"]})。我们按首个分片的顺序读取文章，累计达到 3,000 万个汉字时，保留最后一篇的全文。一共 11,693 篇，30,000,177 个汉字，加上数字、外文和标点，原始目录有 {raw_size:,} 字节。

中途我们改过一次目标。把空格、换行和 Unicode 标点连在一起的整段换成一个占位符。比如“甲，   ”后面接一个换行、再接“乙”，处理后就是“甲｜乙”。竖线在这里代指 U+001E，实际只占一个字节。

**这一步有损。** 它直接拿掉了 {raw_size-SIZE:,} 字节，原来的逗号、空格数和换行方式都丢了。此后约定要逐字节还原的是归并后的单个文件，共 {CHARS:,} 个字符，其中还有 {data["placeholders"]:,} 个占位符。所有最终压缩率都从这份文件算起，zstd 也吃同一份输入。

我们把全文用于训练、调参和重建。这里想知道的是，为了在另一进程还原这些字节，究竟得保存多少东西。没有独立留出集，结果也不能推广成模型读新文章的准确率。

## 第一次失败，给模型一个地址，让它背出原文

最初，我们把原始字节每 64 个切成一块。模型拿到块号和块内位置，预测这里应该出现的字节。词表只有 256 项，照样能表示汉字，“中”在 UTF-8 中是 `E4 B8 AD` 三个字节。麻烦在于，分别猜出的字节拼在一起可能根本不是合法的 UTF-8。

H32 的 BiLSTM 有 {source["params"]:,} 个参数。FP16 权重只占 {source["weight_bytes"]:,} 字节，加上文件目录和清单，看起来已经小于 5 MB。可一对原文，**有 {source["wrong_bytes"]:,} 个字节没猜对**。H256 模型加到 60,000 步，命中率依然只有 {longer["byte_acc"]:.2%}。

为了把原文精确拿回来，我们把每个原字节和预测字节做按位异或，叫 XOR。猜对的地方差值为零。存下差值后，解码时用同一个预测再异或一次，就能找回原字节。差值还要用 zstd 压缩，因为异或本身不会缩短数据。

结果是 H32 这版光纠错流就有 {mb(source["payload_bytes"])} MB。带上权重、路径和清单，总共 {mb(source["archive_bytes"])} MB。直接对原始目录做同口径 zstd 3，只要 {mb(raw_zstd["archive_bytes"])} MB。

## 让它隔一个字填一个空，训练到 1,000 轮

于是我们改成按 Unicode 字符建词表，用从零开始的偶数位作为锚点，原样保留，让双向网络补奇数位。它终于能看到左右两边的字。低置信度时允许它空着，缺的字由纠错流补回。看原始预测时可以做编辑距离对齐，避免漏一个字就把后面全判错。

两张 A5000，每卡 batch 1,024。H64 单层 BiLSTM 确实训满了 1,000 轮。输出阈值固定为 0.10，按所有待填位置计算，第 50 轮猜对了 {acc(hist[50])}，第 1,000 轮是 {acc(hist[1000])}。把阈值降为零，强制填满，最后一轮是 26.79%。

![图 2　同一模型多训练几轮，以及改变架构后的实测](images/02-training.png)

这时我们怀疑是空白、换行和标点干扰了训练。归并分隔符后，字符位置会整体移动。为公平起见，我们只比较两版都要补出的 {int(paired["positions"]):,} 个相同正文位置。50 轮的 Transformer 在这些位置从 {acc(paired,"raw_paired")} 升到 {acc(paired,"normalized_paired")}，多了 {float(paired["delta_pp"]):.2f} 个百分点。

换网络有帮助。在归并文本上，batch 512、50 轮、强制全输出，BiLSTM 为 {acc(large["BiLSTM"],"full_acc")}，Transformer 为 {acc(large["Transformer"],"full_acc")}，条件输出头的 Transformer 为 {acc(large["条件头 Transformer"],"full_acc")}。另两组较小的 Transformer 把每卡 batch 降到 64 和 32，训到 100 轮，分别是 {acc(small["64"],"full_acc")} 和 {acc(small["32"],"full_acc")}。模型规模和优化设置也有变化，不能由此判定大 batch 更好。

当时我们还要求恢复原目录。仅为保留分隔符和边界等，额外文件就有 {side:,} 字节。最终把归并文件定为目标后，才可以省掉这部分。

## 先弄清楚“命中”是怎么算的

接下来用一组较小的 Transformer 做对照。固定归并文本和第 50 轮的权重，只改推理阈值，就能得到下面这张表。

{sweep}

阈值调到 0.6，乍看就有 {acc(curves[.6],"emitted_acc")} 的准确率。可模型只肯填 {acc(curves[.6],"coverage")} 的空。在全部待填位置上，实际只填对了 {acc(curves[.6])}。所以后来我们把覆盖率和两种命中率并排列出。

我们还真做过一个 100% 命中的对照。给原始目录里每个待填位置分配可学习的存储空间，{int(slot["targets"]):,} 个位置全部猜对，纠错只要 {int(slot["edit_bytes"]):,} 字节。但权重膨胀到 {mb(slot["weight_bytes"])} MB，归档 {mb(slot["archive_bytes"])} MB，超过了原始目录的 {mb(raw_size)} MB。

在归并文本上还有一个小得多的满分方案。24 个双向 GRU 专家按块分工，给定偶数位后，{precise["targets"]:,} 个奇数位全部命中。即便如此，量化后的两套权重仍有 {mb(rows[EXACT]["weights"])} MB，加上锚点等共 {mb(measure(rows[EXACT]))} MB。

## 另一个 99%，来自每个字都给提示

我们把归并文本里的 14,255 种字符按频率排序，从 0 开始编号，保存每个 ID 除以 2,048 的余数，也就是低 11 位。双向 LSTM 一次看一块 64 个余数，负责猜每个 ID 的高位。

这就回到了开头的《癸辛雜識》。归并文件的第 727 个字符“辛”编号 1,488，“鋪”编号 3,536。两者相差 2,048，模型拿到的提示都是 1,488。

![图 3　目标、模型直接预测和纠错后恢复的同一片段](images/03-low-bits.png)

这套编号下，哪怕不训练双向网络，每组总是选频率最高的那个字，也有 **{base_acc:.4%}** 的命中率。这个数字可以直接复算，把词表前 2,048 项的频次加起来，除以总字符数就行。

换成混合量化的 BiLSTM，给定低位的字符命中率是 **{fix["accuracy"]:.4%}**，还有 {fix["errors"]:,} 个位置没猜对。熵编码器按模型给的概率把真正的高位编码下来，解码器读回高位，就能把“鋪”改回“辛”。

{layout}

**低位提示的主码流已经占了 {hints/fix["archive_bytes"]:.2%}。** 即使把这份归档里的双向网络和高位纠错流全都免费送掉，余下的数据仍有 {mb(fix["archive_bytes"]-qb-eb)} MB。此时再想把文件压小，最值得花力气的是那些已经保留的内容。

## 直接给真实符号分配概率

一次预测中，真实字符的概率是 0.49 或 0.01，首选都可能猜错。但按理想码长 `−log₂ p` 计算，前者约需 1.03 位，后者约需 6.64 位。两次都记成“错一个字”，就看不出这个差别。

我们开始直接编码完整文本。先把部分简繁写法分到同一个基础字下，另存字形选择。把词表中高频的 4,032 个基础字表示成单个符号，长尾字用转义前缀加一个后续符号。再把相似的文章排在一起，文章长度和逆向恢复顺序也写进归档。

接下来，编码和解码两边从相同状态起步。每恢复一个符号，双方都知道了同一个新事实，便能据此更新下一步的概率。这个做法把一部分存储成本转成了恢复时的计算。只要浮点计算、符号顺序或者更新过程出现偏差，后续概率就可能对不上，因此需要固定实现并做全文验证。

同一批字还可以用几套不同的编号。我们给每套编号各建一个概率模型，按组保存混合比例，用 bits-back rANS 把“选哪一套编号”所用的一部分信息回收。每组比例、编号映射、编码器状态和最终码流，都已计入文件大小。

{comparison}

![图 4　同一份文件，不同配置的完整恢复时间](images/04-decode-speed.png)

表里每 MB 是 1,000,000 字节。完整解码计入读档、初始化或重新学习、还原、内部校验和写出。Python 启动、单独记录的模块导入和外部逐字节复核另计。zstd 与 24 专家版取三次中位数，主要长任务各跑一次。机器有并发负载，表中是实际耗时。

如果要快，双网络版用 GRU 编低位流、BiLSTM 补高位，命中 {fast["accuracy"]:.4%}，在 4090 上完整恢复达到 {float(rows[FAST]["decode_MB_s"]):.2f} MB/s。原始字节实验的 48 组纯推理测试里，最快一组能把预测送回主机到 {float(fastest["host_MB_s"]):.2f} MB/s，可同一配置做完纠错、还原文件和校验后只有 {source["decode_MB_s"]:.2f} MB/s。

如果只求小，上一轮我们停在 {prev:,} 字节，这次又少了 {prev-smallest:,} 字节。{deployments}
{online}
## 离 5 MB 还差多少

5,000,000 字节分给 {CHARS:,} 个字符，每个字符只有 **{8*GOAL/CHARS:.4f} 位**。这次最小归档平均 {8*smallest/CHARS:.4f} 位，还要再省 {smallest-GOAL:,} 字节。

把最小归档拆开看，主码流有 {main:,} 字节。按实际模型概率分摊，汉字约占 {float(han["model_bits"])/8e6:.3f} MB，占位符约占 {float(marker["model_bits"])/8e6:.3f} MB。单是汉字部分就已经超过了 5 MB。这是本次模型的实际成本估计，不能当作中文文本的理论极限。

我们还试了给整包再套一层 zstd。双网络版最好的结果从 {measure(rows[FAST]):,} 字节变成 {int(fast_wrap["after"]):,} 字节，一共省了 {-int(fast_wrap["delta"])} 字节。{target_saving}

现在再看到一个很高的命中率，我会先问，**解码器猜这个字之前，已经拿到了什么？** 它可能拿到了左右锚点、字符编号的一部分，或者已经复原的大段前文。把这些条件连同成本写清楚，命中率才有意义。

## 怎么复核

每个进入归并结果表的归档都由新进程完成恢复。我们逐字节比较输出，并校验路径、文件长度和 SHA-256。归并文件的 SHA-256 是 `{TARGET}`。抽样页同时给出目标、模型直接预测和最终恢复结果，也特意选了错例。样例只用于理解过程，所有统计按全文计算。

[最小归档对应实验]({best["url"]}) · [1,000 轮 BiLSTM]({run_link("k87spbrj")}) · [低位提示实验]({rows[FIXED]["url"]}) · [快速双网络]({rows[FAST]["url"]})。SwanLab 的可见范围取决于项目权限。

数据取自中文维基百科贡献者，使用 [Wikimedia 在 Hugging Face 上的固定修订]({data["card_url"]})，配置 `20231101.zh`，`train` 首分片第 0 至 11,692 行。文中示例来自[《数学》](https://zh.wikipedia.org/wiki/数学)及其[贡献历史](https://zh.wikipedia.org/w/index.php?curid=13&action=history)，做过分隔符归并。文字许可参见上游数据卡、[CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/) 和 [GFDL](https://www.gnu.org/licenses/fdl-1.3.html)。在线 Transformer 基于 Fabrice Bellard 的 [NNCP](https://bellard.org/nncp/)。本实验只研究可逆压缩，不提供保密性。
"""
    return article


STYLE = """
:root{--ink:#142f43;--sub:#476275;--sea:#006e65;--line:#d6e3e6;--foam:#e8f6f1;--paper:#fff;--mist:#f4f8fa}
*{box-sizing:border-box}body{margin:0;background:var(--paper);color:var(--ink);
font-family:system-ui,"PingFang SC","Microsoft YaHei","Noto Sans CJK SC",sans-serif;
font-size:17px;line-height:1.95;overflow-wrap:anywhere;font-variant-numeric:tabular-nums;
-webkit-font-smoothing:antialiased}
nav,main,footer{margin-inline:auto;max-width:900px;padding-inline:26px}
nav{font-size:14px;display:flex;align-items:center;gap:14px;padding-block:22px;flex-wrap:wrap}
nav strong{margin-right:auto;font-weight:750;color:var(--sea)}
nav a{white-space:nowrap}a{color:var(--sea);text-decoration-thickness:1px;text-underline-offset:.24em}
a:hover{color:#a04321}h1{font-size:clamp(29px,4.4vw,46px);line-height:1.38;margin:20px 0 30px;letter-spacing:-.018em}
h1{font-size:clamp(28px,4.85vw,41px);text-wrap:balance}
@media(min-width:780px){h1 span{display:block}}
h2{font-size:clamp(23px,3.1vw,29px);line-height:1.5;margin:52px 0 16px;padding-top:24px;border-top:1px solid var(--line);scroll-margin-top:18px}
main p{margin:0 0 20px}strong{color:#075d56}img{max-width:100%;height:auto;display:block}
figure{margin:32px 0}figure a{display:block}figure img{border:1px solid var(--line);border-radius:6px}
figure figcaption{font-size:14px;text-align:center;color:var(--sub);margin-block:9px}
code{font: .9em/1.7 ui-monospace,Consolas,monospace;color:#244967;background:var(--mist);
padding:.1em .32em;border-radius:.28em;white-space:normal;overflow-wrap:anywhere}
.grid{width:100%;overflow-x:auto;margin:24px 0;border:1px solid var(--line);border-radius:8px}
table{border-collapse:collapse;width:100%;white-space:nowrap;font-size:15px}
th,td{padding:10px 14px;line-height:1.65;text-align:right}td:first-child,th:first-child{text-align:left}
td{border-top:1px solid var(--line)}th{background:#17384c;color:#fff;font-size:14px}
tr:nth-child(2n){background:var(--mist)}tr:hover td{background:var(--foam)}
aside{margin-block:22px;padding:20px 25px;border:1px solid #c2dfd7;background:var(--foam);border-radius:10px}
.chooser{display:flex;align-items:baseline;gap:12px;justify-content:space-between}
.chooser output{font-weight:750;font-size:26px;color:var(--sea)}
aside input{display:block;width:100%;accent-color:var(--sea);margin:16px 0 22px;cursor:pointer}
.meter{display:flex;min-height:28px;border-radius:5px;overflow:hidden;background:#cedddd}
.meter span:first-child{background:#007e74}.meter span+span{background:#b95529}
.legend{display:flex;gap:10px 24px;flex-wrap:wrap;font-size:14px;color:var(--sub);margin-top:9px}
.legend b{margin-left:5px}.legend i{display:inline-block;width:10px;height:10px;margin-right:6px;border-radius:50%}
.summary{line-height:1.7;color:#17453f;padding-top:13px;font-size:16px}
details{background:var(--mist);font-size:15px;padding:13px 21px;border-radius:8px;margin:28px 0}
details summary{cursor:pointer;color:var(--sea);font-weight:700}details ol{line-height:1.9;margin:8px 0;padding-left:22px}
footer{font-size:14px;padding-block:32px 80px;color:var(--sub)}
@media(max-width:600px){body{font-size:16px;line-height:1.86}nav,main,footer{padding-inline:17px}
nav{font-size:13px;gap:10px;padding-block:14px}nav strong{width:100%}h1{margin:10px 0 21px}
h2{margin-top:34px}main p{margin-bottom:16px}figure{margin:23px 0}figure figcaption{font-size:12px}
td,th{padding:8px 6px}table{font-size:13px}th,td:first-child{white-space:normal;font-size:13px;line-height:1.5}
td:first-child{min-width:3.5em}aside{padding:14px}.chooser{font-size:15px}
.legend{font-size:13px;gap:6px 14px}.summary{font-size:14px}}
@media print{nav,details,aside,footer{display:none}body{font-size:11pt;line-height:1.65}
main{max-width:none;padding:0}h1{font-size:23pt}h2{font-size:16pt;page-break-after:avoid}
table,figure,.grid{page-break-inside:avoid}figure img{max-height:60vh;object-fit:contain;margin:auto}
.grid{overflow:visible}table,th,td{font-size:9pt}th{color:#12354b;background:#def3ed}a{color:inherit}}
"""


def slider(folder):
    rows = list(threshold_data(folder).values())
    k = next(i for i,r in enumerate(rows) if float(r["threshold"])==.6)
    return f"""
<aside id="coverage" hidden aria-label="按八个实测阈值比较命中率">
<div class="chooser"><label for="cutoff">拖动查看 8 个实测阈值</label><output for="cutoff" id="level">0.6</output></div>
<input type="range" id="cutoff" min="0" max="{len(rows)-1}" step="1" value="{k}">
<div class="meter" aria-hidden="true"><span id="correct"></span><span id="incorrect"></span></div>
<div class="legend">
<span><i style="background:#007e74"></i>猜对<b id="hit"></b></span>
<span><i style="background:#b95529"></i>写错<b id="miss"></b></span>
<span><i style="background:#a5bdbd"></i>留空<b id="skip"></b></span>
</div><div class="summary" id="sentence" aria-live="polite"></div>
</aside><script>
(()=>{{
const rows={json.dumps([[float(t["threshold"]),int(t["targets"]),int(t["emitted"]),int(t["matched"])] for t in rows])};
const el=id=>document.getElementById(id), pct=x=>(100*x).toFixed(2)+'%';
function show(){{
 const [t,n,out,yes]=rows[+el('cutoff').value];
 el('level').textContent=t.toFixed(1);
 el('correct').style.width=pct(yes/n);
 el('incorrect').style.width=pct((out-yes)/n);
 el('hit').textContent=pct(yes/n);el('miss').textContent=pct((out-yes)/n);el('skip').textContent=pct((n-out)/n);
 el('sentence').textContent='模型填了 '+out.toLocaleString('zh-CN')+' 个位置，其中 '+pct(yes/out)+' 猜对。按全部 '+n.toLocaleString('zh-CN')+' 个待填位置算，猜对了 '+pct(yes/n)+'。';
 el('cutoff').setAttribute('aria-valuetext','输出阈值 '+t.toFixed(1));
}}
el('coverage').hidden=false;el('cutoff').addEventListener('input',show);show();
}})();
</script>"""


def render_html(content, folder):
    body = markdown.markdown(content, extensions=["tables","sane_lists"])
    a,b = TITLE.split("，",1)
    body = body.replace(f"<h1>{TITLE}</h1>",f"<h1>{a}，<span>{b}</span></h1>")
    sections = []
    def heading(m):
        i=len(sections)+1
        sections.append(f'<li><a href="#section-{i}">{m[1]}</a></li>')
        return f'<h2 id="section-{i}">{m[1]}</h2>'
    body = re.sub(r"<h2>(.*?)</h2>",heading,body)
    body = body.replace("<table>",'<div class="grid" tabindex="0" role="region" aria-label="可横向滚动的数据表"><table>').replace("</table>","</table></div>")
    body = body.replace("</table></div>","</table></div>\n"+slider(folder),1)
    images = []
    def picture(m):
        image = folder/"article"/m[2]
        require(image.is_file(),image)
        images.append(image)
        return (f'<figure><a href="{m[2]}" title="查看原图"><img src="{m[2]}" alt="{m[1]}"></a>'
                f'<figcaption>{m[1]}</figcaption></figure>')
    body = re.sub(r'<p><img alt="([^"]+)" src="([^"]+)"\s*/?></p>',picture,body)
    require(len(images)>=4,"Missing article figures")
    body=body.replace('<h2 id="section-1">','<details><summary>查看目录</summary><ol>'+
                      ''.join(sections)+'</ol></details><h2 id="section-1">',1)
    return f"""<!doctype html><html lang="zh-CN">
<head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>{escape(TITLE)}</title><style>{STYLE}</style></head>
<body id="top"><nav><strong>中文文本压缩　/　实验手记</strong>
<a href="../index.html">查看资料</a>
<a href="../statistics/实验统计.xlsx">下载统计表</a><a href="知乎草稿.md">Markdown 稿</a></nav>
<main>{body}</main>
<footer>图表按原始测试记录生成，可点击查看大图。<a href="#top">回到开头</a></footer></body></html>
"""


def build(folder, strict):
    target=folder/"article"
    target.mkdir(parents=True,exist_ok=True)
    content=draft(folder, strict)
    body=render_html(content,folder)
    (target/"知乎草稿.md").write_text(content,encoding="utf-8")
    (target/"index.html").write_text(body,encoding="utf-8")
    print(len(content), "Markdown characters,", body.count("<figure>"), "inline figures")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("delivery",type=Path,nargs="?",default=Path("work/delivery/round2"))
    parser.add_argument("--draft",action="store_true")
    args=parser.parse_args()
    build(args.delivery,not args.draft)
