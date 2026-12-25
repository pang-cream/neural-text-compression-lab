"""Write a readable Excel companion to the exact CSV sources, with an offline index."""
import argparse
import csv
from pathlib import Path
import re
from datetime import datetime

import xlsxwriter

from publication.collect import read, require, RUNS, SIZE, GOAL, CHARS
from publication.figures import csv_rows

TITLES = {
    "name":"实验编号","label":"方法","total_bytes":"归档 B","ratio":"占目标比例","bpc":"位 / 字符",
    "saved_zstd":"相对 zstd 节省","remaining":"超出 5 MB 的字节","main":"主流或提示 B","weights":"权重 B",
    "extra":"字形和纠错 B","other":"其余 B","wall_encode_MB_s":"并行编码 MB/s","cumulative_encode_MB_s":"累计编码 MB/s",
    "decode_MB_s":"完整解码 MB/s","startup_decode_MB_s":"含启动解码 MB/s","decode_s":"完整解码 秒",
    "repeats":"完整解码次数","cpu_slots":"CPU 系数槽","neural_params":"固定网络 + 在线 Transformer 参数",
    "conditional_acc":"提示或锚点命中","form_acc":"给定基础字的字形命中","cpu_greedy":"首树逐位贪心命中",
    "tf_top1":"在线首路 top-1","peer_top1":"在线第二路 top-1","third_top1":"在线第三路 top-1",
    "gpu_max_MiB":"解码单卡峰值 MiB","rss_MiB":"解码进程树 RSS 峰值 MiB","archive_sha256":"归档 SHA-256",
    "encode_single_process_MiB":"编码单进程最大 RSS MiB","decode_single_process_MiB":"解码单进程最大 RSS MiB",
    "encode_tree_rss_MiB":"编码进程树 RSS 峰值 MiB","temporary_bytes":"编码暂存轨迹和路径 B",
    "url":"SwanLab","model":"模型","hidden":"隐藏维度","precision":"部署精度","params":"参数量","batch":"批量",
    "source_bytes":"目标字节","decoder_package":"测试解码包","decoder_manifest_sha256":"包内清单 SHA-256",
    "decoder_sha256":"包 SHA-256","decoder_bytes":"解码包 B","deployment_bytes":"合计 B","deployment_ratio":"合计占比",
    "further_zstd":"再压缩选用 B","group":"分组","epoch":"轮次","steps":"训练步数","parameters":"参数量",
    "weight_bytes":"权重 B","raw_bytes":"原文 B","wrong":"错字节数","byte_acc":"字节命中率","stream_bytes":"码流 B",
    "header_bytes":"清单和头 B","archive_bytes":"归档 B","encode_MB_s":"编码 MB/s","decode_MiB":"解码显存 MiB",
    "sha256":"输出 SHA-256","report":"对应报告","gpu_MB_s":"预测至显存 MB/s","host_MB_s":"预测至主机 MB/s",
    "peak_gpu_MiB":"显存峰值 MiB","wrong_bytes":"错字节数","targets":"待填字符","matched":"命中个数",
    "missing":"漏字","replacements":"错字","emitted":"输出位置数","coverage":"覆盖率","emitted_acc":"输出内命中率","all_acc":"全部待填命中率",
    "edit_bytes":"纠错流 B","inference_MB_s":"预测阶段 MB/s","threshold":"置信度阈值","positions":"共同正文位置",
    "raw_all":"原文全部命中","normalized_all":"归并全部命中","raw_paired":"原文共同位置","normalized_paired":"归并共同位置",
    "delta_pp":"变化 百分点","full_acc":"全输出命中率","body_acc":"全输出正文命中","sidecar_bytes":"原分隔符等 B",
    "restore_MB_s":"原目录恢复 MB/s","method":"预测口径","n":"新符号数","hits":"命中个数","acc":"命中率",
    "loss":"损失 nats / 符号","estimated":"损失是否估计","seconds":"耗时 秒","MB_s":"训练 MB/s","symbols_s":"新符号 / 秒",
    "gpu":"设备","peak_MiB":"显存峰值 MiB","replay":"回放符号","total_symbols_s":"含回放符号 / 秒",
    "samples":"曲线点数","index":"序号","symbols":"累计新符号","count":"本段新符号","accuracy":"命中率",
    "replay_sample_loss":"回放抽样损失","replay_sample_symbols":"回放抽样符号数","train_step":"新符号批次",
    "offset":"起点（从 0 开始）","chars":"字符数","selection":"取样方式","preview":"预测类型","original":"归并目标",
    "predicted":"模型直接预测","peer":"第二路预测","third":"第三路预测","restored":"解码恢复",
    "id":"运行 ID","state":"云端状态","train_loss":"loss 点数","train_acc":"acc 点数","replay_loss":"回放 loss 点数",
    "checked_points":"核对训练值数","code_points":"核对编码值数","created_cn":"记录创建时间（北京时间）",
    "stage":"阶段","question":"实验问题","corpus":"最终需要恢复","change":"方案","finding":"结果与解释",
    "evidence":"数据表","input_bytes":"目标 B","run_id":"运行 ID",
    "media":"静态内容","legacy":"早期曲线及点数","checked_utc":"核对时间 UTC","model_bits":"累计模型位数","bits_per_char":"模型位 / 字符",
    "form_prediction":"给定基础字的字形预测","before_pairs":"字形配对前预测",
    "branch":"词表编号","level":"zstd 级别","before":"再压缩前 B","after":"再压缩后 B","delta":"增减 B",
    "roundtrip":"外层还原相同","verified":"独立全文通过","archive":"对应归档","role":"类型",
    "file":"文件","bytes":"研究权重 B","dtype":"张量类型","tensors":"张量数","profile":"配置",
    "cases":"案例数","note":"说明","stored":"归档内权重 B","encode_s":"再次压缩 秒",
    "zstd":"zstd 版本",
}
PERCENT = set(("ratio saved_zstd conditional_acc form_acc cpu_greedy tf_top1 peer_top1 third_top1 deployment_ratio "
               "byte_acc coverage emitted_acc all_acc raw_all normalized_all raw_paired normalized_paired full_acc "
               "body_acc acc accuracy online_accuracy spelling_accuracy").split())
SHEETS = [
    ("timeline","实验历程","按研究问题排列。时间为对应 SwanLab 记录的创建时间，部分是事后汇总。A 为原始目录，B 为归并后的单文件。"),
    ("comparison","归并文本对比","同一归并文件。主流、权重、字形和纠错、其余四列相加即归档总大小。不同条件命中率分列。"),
    ("deployments","解码包成本","只列已在独立环境核验且清单相符的程序包。合计包括归档和通用解码包，不含系统、库环境和硬件。"),
    ("all-archives","全部归档报告","各次完整恢复都通过字节和 SHA-256 校验。重复基准按报告保留，部分配置有多次独立解码。"),
    ("outer-zstd","外层 zstd","负数表示节省。外层还原与逐字节恢复目标文件是两项独立检查。"),
    ("weights","权重索引","共用权重按归档分行，计算研究文件总计需按文件名去重。在线快照只作研究，解码从初态开始。"),
    ("online-summary","在线训练","CPU 取第一套词表，时间含编码。GPU 取各 Transformer 进程，时间含回放。两类命中率定义不同。"),
    ("online-curves","在线曲线","训练曲线使用本段新符号。回放另列，CPU 早期损失从算术流字节增量估计，后期用实际分支概率。"),
    ("tree-accuracy","各词表命中","对每套词表沿预测概率较高的分支行走，平局向左。多个词表混合的总码长另见归档对比。"),
    ("bit-budget","主流分类","只分解主码流模型位数。头、量化、取整、结束状态及字形数据会产生额外字节。"),
    ("samples","恢复样例","每组 6 条，包含专门挑选的错例。〈分隔〉代表 U+001E，方框可能表示无法直接展示的转义预测。"),
    ("byte-experiments","早期字节模型","保留标点与路径的原始目录。字节命中率在 XOR 纠错前计算。计划 1,000 轮的字节实验实际核验到 100 轮。"),
    ("inference","推理矩阵","原始目录，4090 预热后测三次，展示中位数。只测模型预测和回传，不含完整解码。"),
    ("character-anchors","字符锚点","原始目录，保留偶数位，置信度阈值 0.10。漏字和替换均计入全部待填位置错误。"),
    ("capacity-summary","容量对照","原文目录，用相同锚点比较训练轮次、网络容量和记忆开销。源表为早期实验的舍入值。"),
    ("architecture-summary","原文架构","原文目录，50 轮，预测阶段与完整解码分别计时。源表为早期实验的舍入值。"),
    ("separator-pairs","分隔符配对","只在两版都需要补出的同一批正文位置计算配对差。变化单位为百分点。"),
    ("thresholds","覆盖率与阈值","同一归并 Transformer 训练 50 轮后改变输出阈值。按全部、正文和占位符分组。覆盖率乘输出内命中率等于全部待填命中率。"),
    ("architectures","归并架构","带原分隔符侧流的早期实验。全输出阈值为 0，覆盖和整包阈值为 0.10。预测按归并文件计，恢复按原目录计。"),
    ("swanlab","SwanLab","从云端读回的已完成记录。train/ 的曲线点数分别汇总，早期曲线按原名另列。空格表示未采集或不适用。"),
]
NARROWED = ("name mode total_bytes ratio total_bits_per_character wall_encode_MB_s encode_MB_s decode_MB_s "
            "process_MB_s repeats stored_weights_B params epochs train_MB_s train_MiB stream_params stream_epochs "
            "stream_train_MB_s stream_train_MiB online_params online_CPU_slots accuracy online_accuracy spelling_accuracy "
            "tokens_B hints_B anchors_B anchor_high_B edits_B vocab_B order_B tree_map_B lane_starts_B variants_B "
            "style_B manifest_B header_B archive_sha256 url").split()
TITLES.update({"mode":"归档模式","total_bits_per_character":"位 / 字符","process_MB_s":"含启动解码 MB/s",
    "stored_weights_B":"归档权重 B","epochs":"主训练轮数","train_MB_s":"主训练 MB/s","train_MiB":"主训练显存 MiB",
    "stream_params":"GRU 参数","stream_epochs":"GRU 轮数","stream_train_MB_s":"GRU 训练 MB/s","stream_train_MiB":"GRU 显存 MiB",
    "online_params":"在线 Transformer 参数","online_CPU_slots":"CPU 系数槽","online_accuracy":"在线首路 top-1",
    "spelling_accuracy":"基础字字形命中","tokens_B":"符号码流 B","hints_B":"提示 B","anchors_B":"锚点 B",
    "anchor_high_B":"锚点高位 B","edits_B":"纠错 B","vocab_B":"词表 B","order_B":"文章索引 B",
    "tree_map_B":"词表映射 B","lane_starts_B":"片段起始标记 B","variants_B":"字形 B","style_B":"字形提示 B",
    "manifest_B":"清单 B","header_B":"文件头 B"})
LONG = {"original","predicted","peer","third","form_prediction","before_pairs","restored","media","legacy",
        "question","change","finding"}
TEXT = {"name","model","report","id","sha256","url","archive_sha256","file","archive","original","predicted","zstd",
        "peer","third","restored","state","checked_utc","decoder_sha256","decoder_manifest_sha256","note"} | LONG


def width(k):
    if k=="question": return 28
    if k=="finding": return 53
    if k in ("created_cn","evidence","corpus"): return 27
    if k in LONG: return 48
    if k.endswith("sha256"): return 69
    if k in ("url","name","file","label","method","checked_utc","model","decoder_package","gpu","archive"): return 35
    if k in ("report","note"): return 58
    if k in ("group","preview"): return 24
    return max(16,min(26,len(TITLES.get(k,k))*1.7+4))


def cell(v,k):
    if v is None or v in ("","—"):return None,"plain"
    if k in TEXT:return v,"wrap" if k in LONG else "plain"
    if v in ("True","False"):return ("是" if v=="True" else "否"),"plain"
    if isinstance(v,str) and v.endswith("%") and re.fullmatch(r"[-.0-9]+%",v):return float(v[:-1])/100,"percent"
    if isinstance(v,str) and re.fullmatch(r"-?\d+(,\d{3})*(\.\d+)?([Ee][+-]?\d+)?",v):
        s=v.replace(",","")
        v=float(s) if "." in s or "e" in s.lower() else int(s)
    if k in PERCENT:return v,"percent"
    if isinstance(v,int):return v,"int"
    if isinstance(v,float):
        return v,("rate" if "MB_s" in k or k in ("loss","replay_sample_loss","bpc","bits_per_char","delta_pp",
                                               "total_bits_per_character") else "float")
    return v,"wrap" if k in LONG else "plain"


def build(folder):
    stats=folder/"statistics"
    meta=read(stats/"summary.json")
    sheets=[s for s in SHEETS if (stats/(s[0]+".csv")).exists()]
    target=stats/"实验统计.xlsx"
    formats={}
    with xlsxwriter.Workbook(target,{"strings_to_formulas":False,"strings_to_urls":False}) as wb:
        wb.set_properties({"title":"中文文本压缩实验统计","author":"中文文本压缩实验","created":datetime(2026,12,21)})
        def fmt(**kw):
            return wb.add_format(dict({"font_name":"Microsoft YaHei","font_size":10,"valign":"vcenter",
                                      "font_color":"#143043"},**kw))
        big=fmt(font_size=17,bold=True,font_color="#FFFFFF",bg_color="#123348",indent=1)
        note=fmt(bg_color="#DBF1EC",font_color="#155750",text_wrap=True,indent=1)
        col=fmt(bold=True,font_color="#FFFFFF",bg_color="#077B72",text_wrap=True,align="center")
        link=fmt(underline=1,font_color="#1A58A7",bold=True,indent=1)
        for alt,bg in enumerate(("#FFFFFF","#F2F6F8")):
            for key,code in {"plain":"General","int":"#,##0","percent":"0.0000%;[Red]-0.0000%;0.0000%",
                             "float":"#,##0.00","rate":"0.000000","wrap":"General"}.items():
                formats[key,alt]=fmt(num_format=code,bg_color=bg,text_wrap=(key=="wrap"),
                                     align="left" if key in ("plain","wrap") else "right",indent=1)
        intro=wb.add_worksheet("导读")
        intro.hide_gridlines(2)
        intro.set_column("A:A",26)
        intro.set_column("B:B",32)
        intro.set_column("C:C",24)
        intro.set_column("D:D",27)
        intro.set_column("E:E",22)
        intro.set_row(0,43)
        intro.merge_range("A1:E1","中文文本压缩   /   实验统计与复核入口",big)
        intro.merge_range("A2:E2","原始目录和归并目标分别统计。全文恢复经过独立进程、逐字节比较与 SHA-256 校验。",note)
        intro.set_row(1,32)
        cards=[("归并目标 B",SIZE),("码点",CHARS),("最小归档 B",meta["best_bytes"]),
               ("占归并文本",meta["best_bytes"]/SIZE),("超出 5 MB 的字节",meta["best_bytes"]-GOAL)]
        intro.set_row(3,28)
        intro.set_row(4,28)
        for j,(key,value) in enumerate(cards):
            intro.write(3,j,key,col)
            intro.write(4,j,value,fmt(bold=True,font_size=15,font_color="#00756D",align="center",
                                    num_format="0.0000%" if j==3 else "#,##0",bg_color="#E9F6F3"))
        intro.merge_range("A7:E7",f"最小归档为 {meta['best']}。归并文件共 {meta['records']} 份报告，记录了 {meta['recovery_trials']} 次独立恢复。",note)
        intro.set_row(6,31)
        intro.merge_range("A8:E8","仅对归并后的单文件承诺本轮无损。原文的标点与空白写法已舍弃。未用独立留出集，空白字段表示不适用或未测。",note)
        intro.set_row(7,31)
        intro.freeze_panes(8,1)
        for idx,(source,name,desc) in enumerate(sheets):
            index=9+idx
            intro.set_row(index,38)
            intro.write_url(index,0,f"internal:'{name}'!A1",link,f"{idx+1:02d}  {name}")
            intro.merge_range(index,1,index,4,desc,formats["wrap",idx%2])
            report=csv_rows(folder,source)
            keys=NARROWED if source=="all-archives" else list(report[0])
            sh=wb.add_worksheet(name)
            sh.hide_gridlines(2)
            sh.set_zoom(87)
            sh.set_tab_color("#007F78" if idx<10 else "#2859A4")
            sh.freeze_panes(4,1)
            sh.set_row(0,37)
            sh.set_row(1,39)
            sh.set_row(2,24)
            sh.set_row(3,39)
            cap=min(len(keys)-1,6)
            sh.merge_range(0,0,0,cap,f"{idx+1:02d}  /  {name}",big)
            sh.merge_range(1,0,1,cap,desc,note)
            sh.write_url(2,0,"internal:'导读'!A1",link,"返回导读")
            sh.merge_range(2,1,2,cap,f"来源  {source}.csv     ·     {len(report)} 条记录",formats["plain",0])
            for j,key in enumerate(keys):
                sh.set_column(j,j,width(key))
                label="外层解压 秒" if key=="decode_s" and source=="outer-zstd" else TITLES.get(key,key)
                sh.write(3,j,label,col)
            sh.autofilter(3,0,len(report)+3,len(keys)-1)
            for rowno,row in enumerate(report,4):
                sh.set_row(rowno,151 if source=="samples" else 64 if source=="swanlab" else 75 if source=="timeline" else 22)
                for j,k in enumerate(keys):
                    v,kind=cell(row[k],k)
                    if k=="url" and v:
                        require(v.startswith(RUNS),"Unexpected link in experiment list")
                        sh.write_url(rowno,j,v,link,"查看实验 "+v.rsplit("/",1)[-1])
                    else:
                        sh.write(rowno,j,v,formats[kind,rowno%2])
            if source in ("comparison","all-archives","inference"):
                key="total_bytes" if source!="inference" else "host_MB_s"
                j=keys.index(key)
                sh.conditional_format(4,j,len(report)+3,j,{"type":"data_bar","bar_color":"#63C3AF"})
            sh.set_landscape()
            sh.repeat_rows(0,3)
            sh.fit_to_pages(1,0)
    from openpyxl import load_workbook
    check=load_workbook(target,read_only=False)
    require(len(check.worksheets)==len(sheets)+1 and check["导读"]["C5"].value==meta["best_bytes"],target)
    for source,name,_ in sheets:
        ws=check[name]
        require(ws.max_row==len(csv_rows(folder,source))+4 and bool(ws.auto_filter.ref)
                and ws.freeze_panes=="B5",name)
        require(not any(c.data_type=="f" for r in ws for c in r),"Unexpected executable spreadsheet cell")
    check.close()
    print(target,len(sheets)+1,"sheets")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("delivery",type=Path,nargs="?",default=Path("work/delivery/round2"))
    build(p.parse_args().delivery)
