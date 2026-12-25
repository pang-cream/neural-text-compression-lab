"""Measure a fresh encoder and decoder, check the whole corpus, then publish static samples."""
import argparse
from hashlib import sha256
from html import escape
import json
import os
from pathlib import Path
import re
import shutil
from statistics import median
import subprocess
import sys
from tempfile import TemporaryDirectory
import time

import numpy as np

from corpus import compare, tokenize
from inference_report import html_table
from separator_probe import separator_mask


def tree_rss(pid):
    """Sample the codec and the processes it started, without other users' jobs."""
    total=0
    queued=[pid]
    seen=set()
    while queued:
        proc=queued.pop()
        if proc in seen:
            continue
        seen.add(proc)
        path=Path("/proc")/str(proc)
        try:
            total+=int((path/"statm").read_text().split()[1])*os.sysconf("SC_PAGE_SIZE")
            children=path/"task"/str(proc)/"children"
            queued.extend(map(int,children.read_text().split()))
        except (OSError,ValueError,IndexError,AttributeError):
            # A short-lived child may have exited since the last sample.
            continue
    return total


def run_codec(*args, decoder=None):
    root = Path(__file__).resolve().parent
    cmd = [sys.executable]
    options = {}
    if decoder is not None:
        if args[0] != "decode":
            raise ValueError("A decoder-only package cannot encode")
        root = decoder.resolve()
        cmd += ["-E", "-s"]
        options.update(cwd=root,env={k:v for k,v in os.environ.items()
                                    if not k.startswith(("BRG_", "PYTHON"))})
    cmd += [str(root / "bridge_codec.py"), *map(str, args)]
    start = time.perf_counter()
    peak=0
    with subprocess.Popen(cmd,stdout=subprocess.PIPE,text=True,**options) as worker:
        try:
            while True:
                try:
                    output,_=worker.communicate(timeout=.5)
                    break
                except subprocess.TimeoutExpired:
                    peak=max(peak,tree_rss(worker.pid))
        except BaseException:
            worker.kill()
            worker.wait()
            raise
        if worker.returncode:
            raise subprocess.CalledProcessError(worker.returncode,cmd,output=output)
    result=json.loads(output)
    if peak:
        result["process_tree_rss_peak_MiB"]=peak/2**20
    result["process_seconds"] = (time.perf_counter() - start +
                                 result.get("base_process_seconds",result.get("trace_seconds", 0)) -
                                 result.get("trace_wait_seconds",0))
    if decoder is not None:
        result["decoder_manifest_sha256"]=sha256((root / "SHA256SUMS").read_bytes()).hexdigest()
    return result


def samples_html(source, restored, samples, whole=False, keep=False, marker=None, spec=None):
    original = tokenize(source)[1].decode("utf-8", "surrogateescape")
    decoded = tokenize(restored)[1].decode("utf-8", "surrogateescape")
    if not keep and marker is None:
        _, separator, continuation = separator_mask(original)
        positions = np.append(np.flatnonzero(~continuation), len(original))
    rows = []
    direct = samples[0].get("preview") if samples else None
    extra_spelling = bool(samples and "spelling" in samples[0])
    branches = bool(samples and "alternative_predictions" in samples[0])
    info = (spec or {}).get("adaptive", {})
    whole = whole or bool(direct)
    for sample in samples:
        offset = sample["token_offset"]
        if marker is not None:
            start, end = offset, offset + sample["size"]
            normalized = original[start:end].replace(chr(marker), "〈分隔〉")
        elif keep:
            start, end = offset, offset + sample["size"]
            normalized = original[start:end]
        else:
            start, end = positions[offset], positions[offset + sample["size"]]
            normalized = "".join("〈分隔〉" if separator[j] else original[j]
                                 for j in positions[offset:offset + sample["size"]])
        # The UTF-32 preview substitutes U+FFFD for surrogate-escaped invalid bytes.
        shown = normalized.encode("utf-32-le", "surrogatepass").decode("utf-32-le", "replace")
        if shown != sample["restored"] or original[start:end] != decoded[start:end]:
            raise ValueError("Sample differs from the independently read original")
        kind = "错例" if sample.get("selection") == "error" else "均匀"
        extra = ()
        if extra_spelling:
            ref = re.findall("〈分隔〉|.",shown,flags=re.DOTALL)
            hyp = re.findall("〈分隔〉|.",sample["spelling"],flags=re.DOTALL)
            cell = "".join(escape(y) if y==x else "<mark>"+escape(y)+"</mark>"
                           for x,y in zip(ref,hyp,strict=True))
            extra = (cell,)
        if direct == "phrase":
            cells = (f"{kind}<br>{int(start):,}", escape(shown), escape(sample["predicted"]), *extra,
                     escape(decoded[start:end].replace(chr(marker), "〈分隔〉")))
            rows.append("<tr>" + "".join(f"<td>{cell}</td>" for cell in cells) + "</tr>")
            continue
        reference = list(shown) if keep else re.findall("〈分隔〉|.", shown, flags=re.DOTALL)
        predicted = (list(sample["predicted"]) if keep
                     else re.findall("〈分隔〉|.", sample["predicted"], flags=re.DOTALL))
        if len(reference) != sample["size"] or len(reference) != len(predicted):
            raise ValueError("The bridge preview must contain one character per position")
        count = errors = 0
        target, guess = [], []
        for index, (left, right) in enumerate(zip(reference, predicted, strict=True), offset):
            if not whole and index % 2 == 0 and left != right:
                raise ValueError("A stored anchor changed in the preview")
            count += int(whole or index % 2)
            errors += int(left != right)
            for word, line in ((left, target), (right, guess)):
                cell = escape(word)
                line.append(cell if left == right else f"<mark>{cell}</mark>")
        label = f"{kind}<br>{int(start):,}<br>命中 {count-errors}/{count}"
        if direct and direct!="form":
            label = f"{kind}<br>{int(start):,}"
        prediction_cell = "".join(guess)
        if branches:
            profile = escape(info["profile"])
            prediction_cell = f"<b>① {profile}</b><br>" + prediction_cell
            for key,number,text in zip(("peer","stack"),("②","③"),
                                       sample["alternative_predictions"],strict=True):
                line = list(text) if keep else re.findall("〈分隔〉|.",text,flags=re.DOTALL)
                value = "".join(escape(y) if x==y else f"<mark>{escape(y)}</mark>"
                                for x,y in zip(reference,line,strict=True))
                profile = escape(info[key]["profile"])
                prediction_cell += (f"<details><summary>{number} {profile}</summary>"
                                    f"{value}</details>")
        if "before_pairs" in sample:
            text=sample["before_pairs"]
            before = list(text) if keep else re.findall("〈分隔〉|.",text,flags=re.DOTALL)
            line = "".join(escape(y) if x==y else f"<mark>{escape(y)}</mark>"
                           for x,y in zip(reference,before,strict=True))
            other = f"<details><summary>读取成对提示前</summary>{line}</details>"
            if extra_spelling:
                extra = (extra[0]+other,)
            else:
                prediction_cell += other
        if marker is None:
            cells = (label, escape(original[start:end]), "".join(target), prediction_cell,
                     escape(decoded[start:end]))
        else:
            final = escape(decoded[start:end].replace(chr(marker), "〈分隔〉"))
            cells = (label, "".join(target), prediction_cell, *extra, final)
            if direct == "restored":
                cells = (label, "".join(target), final)
        rows.append("<tr>" + "".join(f"<td>{cell}</td>" for cell in cells) + "</tr>")
    representation = "原始字符" if keep else "归并后的原文"
    note = "空白和标点逐个预测。" if keep else "每个〈分隔〉代表连续的空白或标点。"
    headers = f"<th>原文</th><th>{representation}</th>"
    if marker is not None:
        headers = "<th>处理后的原文</th>"
        note = f"〈分隔〉显示文件中的单个 U+{marker:04X} 字符。最终文本保留该字符。"
    prediction = "<th>纠错前文本</th>"
    if direct in ("online", "online-base"):
        prediction = "<th>仅看已解码前缀的逐位置预测</th>"
    if direct == "restored":
        prediction = ""
    if direct == "phrase":
        prediction = "<th>在线模型首选词组</th>"
    if direct == "form":
        prediction = "<th>基础字已知时的字形预测</th>"
    if extra_spelling:
        prediction += "<th>基础字已知时的字形预测</th>"
    table = (f"<table><thead><tr><th>原文字符位置</th>{headers}{prediction}"
             "<th>最终恢复文本</th></tr></thead><tbody>" + "".join(rows)
             + "</tbody></table>")
    detail = ("橙色标出纠错前猜错的字符。均匀样本按位置抽取，错例特意选在错字附近。"
              "抽样不用于估计总体命中率。命中数只统计待补位置。")
    title = "原文、纠错前预测与最终恢复"
    if direct in ("online", "online-base"):
        title = "原文、在线预测与实际解码"
        detail = ("中列使用每个字符首个符号的在线模型首选值，橙色标出差异。"
                  "□ 表示预测了长尾组或未分配的符号。模型每步读取已解出的历史，"
                  "不把上一处猜错的字符继续喂给模型。右列来自完整熵解码。")
        if direct == "online-base":
            detail += "中列预测基础字符，简繁和大小写差异也会标橙，实际字形由独立码流给出。"
        if branches:
            detail += ("展开②和③可在同一位置比较三路 Transformer 的独立预测。"
                       "最终恢复使用三路概率和两套字符编号。")
        elif info.get("stack"):
            detail += "首选值来自第一路 Transformer，最终还原时三路模型和两套字符编号共同参与解码。"
        elif info.get("peer"):
            detail += "中列显示第一路 Transformer 的首选值。熵解码同时使用两路模型及 CPU 上下文。"
    if direct == "restored":
        title, detail = "原文与实际解码", "本组直接用上下文概率编码，没有单独的待纠错文本。"
    if direct == "phrase":
        title = "原文、词组预测与实际解码"
        detail = ("中列依次显示起点落在片段内的词组首选值。预测条件为已解出的词组前缀。"
                  "词组长度可变，预览不补齐或截短。□ 表示长尾组或未分配符号。"
                  "分流时只预测基础字形。右列来自完整熵解码。")
    if direct == "form":
        title = "原文、字形预测与完整恢复"
        detail = ""
    if extra_spelling or direct=="form":
        detail += ("字形预测已知全文基础字和此前已恢复的写法，当前字形码尚未读取。"
                   "无歧义的字符直接保留。部分片段特意抽自字形错例。")
        span=(spec or {}).get("form_span") or 0
        version=(spec or {}).get("form_version",0)
        if version>=3:
            detail+="先恢复掩码指定的字形，再据两侧已解出的字形恢复其余位置。掩码也计入归档。"
        if version>=4:
            detail+="模型还参考了全文基础字的搭配和相似词组此前的写法。"
        if version==5:
            detail+=("对于配对的二选一位置，额外预测并编码两个位置是否同时采用指定写法。"
                     "本列显示读取提示后的预测，展开可看读取提示前的结果。提示也占用存储空间。")
        if span>0:
            detail+=f"每 {span} 个歧义位置额外存储一位多数提示，已计入归档。"
        if span<0:
            detail+=f"每 {abs(span)} 个歧义位置先解一个字形锚点。"
    if not direct and spec:
        bits=spec.get("model",{}).get("hint_bits",0)
        if bits and spec.get("layout")=="all-codes":
            detail+=f"预测条件包含全体位置已解出的低 {bits} 位。"
            if spec.get("correction")=="adaptive":
                detail+="已解出的高位也可参与后续预测。"
        elif spec.get("mode")=="bridge":
            detail+="偶数位锚点已给出，命中率只统计奇数位。"
    return ("<!doctype html><meta charset='utf-8'><title>原文和完整恢复</title>"
            "<style>body{font:14px system-ui;color:#1e293b}table{table-layout:fixed;width:100%;"
            "border-collapse:collapse}td,th{padding:10px;vertical-align:top;white-space:pre-wrap;"
            "overflow-wrap:anywhere;border-bottom:1px solid #ccc}th{background:#edf1f7}"
            "th:first-child{width:10%}mark{background:#ffd6a5;color:#651b00}"
            "summary{cursor:pointer;color:#025a79;font-weight:600;padding-top:8px}</style>"
            f"<h2>{title}</h2><p>{detail}{note}全文已逐字节核对。</p>"
            + table)


def display(value, fmt):
    return format(value, fmt) if value is not None else "—"


def training_totals(train):
    epochs = train.get("initial_epochs", 0) + train["completed_epochs"]
    refine = train.get("refinement", {})
    seconds = train.get("initial_seconds", 0) + train["seconds"] + refine.get("seconds", 0)
    peaks = (train.get("initial_peak_gpu_MiB"), train.get("peak_gpu_MiB"), refine.get("peak_gpu_MiB"))
    return (epochs, train["source_bytes"] * epochs / seconds / 1e6,
            max((peak for peak in peaks if peak is not None), default=None))


def online_parameters(packed):
    if "online_params" in packed:
        return packed["online_params"]
    if "online" in packed["spec"]:
        from online_payload import parameters
        info = packed["spec"]["online"]
        return parameters(info["profile"], info["symbols"])
    return 0


def peak_memory(result):
    # NNCP allocates outside PyTorch. Prefer NVML samples of the two codec
    # processes during the online phase, and retain both components in JSON.
    candidates = (result.get("peak_gpu_MiB"), result.get("online_processes_MiB"))
    return max((x for x in candidates if x is not None), default=None)


def summary_html(results):
    from dense.stats import adaptive_slots
    quality, storage, speed, training, errors, streams, adaptive = [], [], [], [], [], [], []
    buffers = []
    networks = []
    stacks = []
    pipelines = []
    resident = []
    branches = []
    direct_rows=[]
    direct_only=all(r["encode"]["mode"] in ("tokens","zstd") for _,r in results)
    attribution = []
    forms = []
    pair_stats = []
    form_methods={3:"按字分组",4:"上下文与复现词组",5:"复现词组与成对提示"}
    normalized = results[0][1]["encode"]["spec"].get("normalized_target", False)
    for name, result in results:
        packed, decoded = result["encode"], result["decode"]
        spec = packed["spec"]
        train = packed.get("train", {})
        parts = packed["segments"]
        if packed.get("branch_quality"):
            info=spec["adaptive"]
            labels=[spec.get("order_policy","频次"),info["stack"]["policy"],
                    *info["stack"].get("extra_policies",[])]
            for label,row in zip(labels,packed["branch_quality"],strict=True):
                branches.append((name,label,f'{info["count"]:,}',f'{row["hits"]:,}',
                                 f'{row["acc"]:.4%}',f'{row["loss"]:.6f}'))
        if "process_tree_rss_peak_MiB" in packed or "process_tree_rss_peak_MiB" in decoded:
            resident.append((name,display(packed.get("process_tree_rss_peak_MiB"),",.1f"),
                             display(decoded.get("process_tree_rss_peak_MiB"),",.1f")))
        if packed.get("pipeline_seconds"):
            pipelines.append((name,"文件时间估算" if packed["pipeline_estimated_start"] else "程序计时",
                              f'{packed["pipeline_seconds"]:,.1f}',f'{packed["pipeline_MB_s"]:.6f}',
                              f'{packed["seconds"]:,.1f}',f'{packed["MB_s"]:.6f}',
                              f'{decoded["seconds"]:,.1f}',f'{result["decode_MB_s"]:.6f}'))
        if sum(parts.values()) != packed["archive_bytes"] or not result["verification"]["verified"]:
            raise ValueError("Only verified, fully costed benchmarks can be published")
        bits = packed.get("hint_bits_per_target", 0)
        if decoded.get("spelling"):
            s = decoded["spelling"]
            forms.append((name, f'{s["positions"]:,}', f'{s["ambiguous"]:,}',
                          f'{1-s["majority_errors"]/s["positions"]:.4%}', f'{s["accuracy"]:.4%}',
                          display(s.get("body_accuracy"),".4%"), display(s.get("ambiguous_accuracy"),".4%"),
                          f'{s["errors"]:,}',f'{parts["variants"]:,}',f'{parts.get("style",0):,}',
                          form_methods.get(spec.get("form_version"),display(spec.get("form_span"),"d"))))
            if "before_pairs_errors" in s:
                if s["mask_bytes"]+s["pair_bytes"]!=parts["style"]:
                    raise ValueError("Pair flags are not fully accounted for")
                pair_stats.append((name, f'{s["pair_count"]:,}', f'{s["both_count"]:,}',
                                   f'{s["determined_positions"]:,}', f'{s["before_pairs_accuracy"]:.4%}',
                                   f'{s["accuracy"]:.4%}', f'{s["mask_bytes"]:,}',f'{s["pair_bytes"]:,}',
                                   f'{parts["variants"]:,}',f'{parts["variants"]+parts["style"]:,}'))
        if packed.get("bit_budget"):
            from dense.budget import LABELS, CATEGORIES
            budget = packed["bit_budget"]
            for group, label in zip(CATEGORIES, LABELS, strict=True):
                if group not in budget["groups"]:
                    continue
                item = budget["groups"][group]
                attribution.append((name, label, f'{item["chars"]:,}',
                                    f'{item["bits_per_char"]:.4f}', f'{item["model_bits"]/8e6:.5f}',
                                    f'{item["model_bits"]/budget["model_bits"]:.3%}'))
        if packed["mode"] == "table":
            kind = f'{spec["neighbors"]} 邻字记忆表'
        elif packed["mode"] == "prior":
            kind = (f'{bits} 位 · 在线高位预测' if spec.get("correction")=="adaptive"
                    else f'{bits} 位 · 只选最高频')
        elif spec["layout"] == "all-codes":
            kind = f'全字符 {bits} 位'
        elif bits:
            kind = f'锚点 + {bits} 位'
        elif packed["mode"] == "bridge":
            kind = "仅锚点"
        else:
            kind = "直接压缩"
        if spec.get("keep_separators"):
            kind = "原文 · " + kind
        if spec.get("payload_codec") == "nncp":
            kind += " · 在线 Transformer"
        if (spec.get("adaptive", {}).get("mix") or spec.get("stream_mix") or "hint_context" in spec):
            kind += " · 上下文混合"
        if "order" in parts:
            kind += " · 文章重排"
        if "variants" in parts:
            kind += " · 字形分流"
        if spec.get("form_span",0)<0:
            kind += " · 先解部分字形"
        if "style" in parts:
            kind += " · "+form_methods.get(spec.get("form_version"),"局部多数提示")
        if "phrases" in parts:
            kind += " · 词组"
        if any(k in spec for k in ("adaptive", "online", "stream_mix", "hint_context", "quotient")):
            info = next(spec[k] for k in ("adaptive", "online", "stream_mix", "hint_context", "quotient") if k in spec)
            emitted = packed.get("online_tokens", info.get("count", packed["tokens"]))
            params = online_parameters(packed)
            slots = adaptive_slots(packed)
            if any(slots.values()):
                buffers.append((name, *(f"{n:,}" for n in slots.values()), "0"))
            if slots["lexical"]:
                kind += " · 在线词向量"
            if slots["recurrent"]:
                kind += " · 门控递归"
            if info.get("mixer"):
                kind+=" · 概率校准"
            if info.get("mixer")=="lstm":
                kind+=" · 在线 LSTM"
            label=info.get("profile","CPU 混合")
            accuracy=display(packed.get("online_acc"), ".4%")
            if "peer" in info:
                label+=" + "+info["peer"]["profile"]
                accuracy="各路见下表"
                if "stack" in info:
                    label+=" + "+info["stack"]["profile"]
                    kind+=" · 三模型"
                else:
                    kind+=" · 双模型"
            if "stack" in info:
                policies=[info["stack"]["policy"],*info["stack"].get("extra_policies",[])]
                kind+=f" · {len(policies)+1} 套词表"
                if "mlp" in info["stack"]:
                    kind+=f" · {info['stack']['mlp']} 维前馈网络"
                t=packed["tree_costs"]
                indiv=t.get("individual_bits") or [t["first_bits"],t["second_bits"]]
                if len(indiv)!=1+len(policies):
                    raise ValueError("Missing tree estimates")
                stacks.append((name,spec.get("order_policy","频次")," / ".join(policies),
                               f'{indiv[0]/8:,.0f}'," / ".join(f'{v/8:,.0f}' for v in indiv[1:]),
                               f'{t["mixture_bits"]/8:,.0f}',
                               f'{parts["tree_map"]:,}', f'{parts.get("lane_starts",0):,}',
                               f'{packed.get("model_framing_bytes",0):,}',f'{t["prior_bytes"]:,}',
                               f'{parts["tokens"]:,}'))
            models=packed.get("online_models",[packed] if packed.get("online_acc") is not None else [])
            for i, model in enumerate(models):
                portion=info["peer"]["primary_percent"] if "peer" in info else 100
                profile=model.get("profile",info.get("profile"))
                networks.append((name,profile, "第二词表" if i==2 else f"{(100-portion if i else portion)}%",
                                 f'{model["online_params"]:,}', display(model.get("online_acc"),".4%"),
                                 display(model.get("online_seconds"),".2f"),
                                 f'{model["online_tokens"]/model["online_seconds"]:.1f}',
                                 f'{packed["source_bytes"]/model["online_seconds"]/1e6:.5g}',
                                 display(model.get("online_peak_MiB"),".0f")))
            adaptive.append((name, label,
                             f"{params:,}", "0", f"{emitted:,}",
                             accuracy,
                             display(packed.get("online_seconds", packed.get("context_seconds", packed.get("stream_seconds"))), ".2f"),
                             display(decoded.get("online_seconds", decoded.get("context_seconds", decoded.get("stream_seconds"))), ".2f"),
                             display(packed.get("online_peak_MiB"), ".0f"),
                             display(decoded.get("online_peak_MiB"), ".0f"),
                             display(info.get("memory"), "d"), display(info.get("rate"), "d"),
                             display(info.get("features"), "d")))
        if spec.get("model", {}).get("block_signal"):
            kind += " + 块号"
        if spec.get("model", {}).get("address_width"):
            kind += " + 低多样性块的位置投影"
        elif spec.get("model", {}).get("duplicate_signal"):
            kind += " + 重复块位置"
        elif spec.get("model", {}).get("position_signal"):
            kind += " + 位置"
        if "stream_model" in spec:
            kind += " · 提示流 GRU" if spec["layout"] == "all-codes" else " · 锚点 GRU"
            aux = packed["stream_train"]
            epochs, rate, peak = training_totals(aux)
            streams.append((name, f'{train.get("params", 0) + aux["params"]:,}', f'{aux["params"]:,}',
                            epochs, f"{rate:.2f}", display(peak, ".1f"), spec["stream_precision"].upper(),
                            f'{packed["stream_bits_per_token"]:.4f}', f'{parts["stream_weights"]:,}',
                            f'{parts.get("weights", 0):,}'))
        odd = packed.get("odd_positions", packed)
        if "targets" in packed:
            errors.append((name, f'{packed["targets"] - packed["correct"]:,}',
                           f'{packed["body_targets"] - packed["body_correct"]:,}',
                           f'{packed["targets"] - packed["correct"] - packed["body_targets"] + packed["body_correct"]:,}',
                           display(parts.get("edits", 0), ","), "0"))
        quality.append((name, kind, display(packed.get("targets"), ","),
                        display(packed.get("accuracy"), ".6%"), display(packed.get("body_accuracy"), ".6%"),
                        display(odd.get("accuracy"), ".6%"), f'{packed["archive_bytes"]/1e6:.3f}',
                        f'{packed["ratio"]:.2%}', f'{result["decode_MB_s"]:.5g}'))
        if direct_only:
            direct_rows.append((name,"zstd "+str(spec["level"]) if packed["mode"]=="zstd" else kind,
                                f'{packed["archive_bytes"]:,}',f'{packed["ratio"]:.3%}',
                                display(packed.get("online_acc"),".4%"),
                                display(decoded.get("spelling",{}).get("accuracy"),".4%"),
                                f'{packed["MB_s"]:.5g}',f'{result["decode_MB_s"]:.5g}',"0"))
        # Joint streams have no unique per-component allocation.
        data = sum(parts.get(k, 0) for k in ("joint", "raw", "tokens"))
        other = sum(parts.get(k, 0) for k in ("header", "vocab", "manifest", "dictionary", "separators", "hint_map",
                                              "tree_map","lane_starts"))
        weights = parts.get("weights", 0) + parts.get("stream_weights", 0)
        anchors = parts.get("anchors", 0) + parts.get("anchor_high", 0)
        storage.append((name, display(weights or None, ","), display(anchors or None, ","),
                        display(parts.get("hints", parts.get("table")), ","), f"{data:,}" if data else "—",
                        display(parts.get("edits"), ","), display(parts.get("order"), ","),
                        display(parts.get("variants",0)+parts.get("style",0) or None, ","),
                        display(parts.get("phrases"), ","),
                        f"{other:,}", f'{packed["archive_bytes"]:,}'))
        speed.append((name, display(spec.get("batch"), ","), f'{packed["MB_s"]:.5g}',
                      display(result.get("inference_MB_s"), ".5g"), f'{result["decode_MB_s"]:.5g}',
                      f'{result["process_decode_MB_s"]:.5g}', display(peak_memory(decoded), ".1f"),
                      len(result["trials"]), f'{result["verification"]["files"]:,}'))
        if train:
            epochs, speed_train, train_peak = training_totals(train)
            training.append((name, f'{train["params"]:,}', epochs, train["batch_per_gpu"],
                             f"{speed_train:.2f}", display(train_peak, ".1f"),
                             "混合位宽" if spec.get("weight_plan") else spec["precision"].upper(),
                             spec.get("compute", "fp16").upper(),
                             spec.get("correction", "bitmap"),
                             display(train.get("refinement", {}).get("seconds"), ".2f")))
    blocks = [
        ("已核验的完整归档", ("配置","模型","归档 B","占原文","首路下一符号命中","已知基础字的字形命中",
                          "编码 MB/s","完整恢复 MB/s","恢复错误字节"),direct_rows),
        ("并行编码与完整恢复 · 并行时间从最早一路读取原文算到归档落盘，累计时间按每路训练分别计入",
         ("配置","起点","并行编码秒","并行 MB/s","累计编码秒","累计 MB/s","恢复秒","恢复 MB/s"),pipelines),
        ("主机内存 · 每 0.5 秒汇总同一编解码进程树的 RSS，可能重复计算共享页，不含单独启动的训练进程",
         ("配置","编码峰值 MiB","解码峰值 MiB"),resident),
        ("各词表的在线预测 · 每次选条件概率较高的子树，同概率选左。长尾字占两个符号",
         ("配置","编号","符号数","贪心命中","贪心命中率","平均损失 nats/符号"),branches),
        ("命中率和完整归档", ("配置", "可见信息", "待预测数", "全部", "正文", "仅奇数位",
                            "归档 MB", "占原文", "恢复 MB/s"), [] if direct_only else quality),
        ("多词表 · 前三项长度由条件概率估算，实际码流含模型头、先验、状态和种子，编号映射及边界另计",
         ("配置","首路编号","其余编号","首路估算 B","其他各路估算 B","混合估算 B","映射 B",
          "边界 B","模型头 B","先验 B","实际码流 B"),stacks),
        ("纠错前后", ("配置", "猜错总数", "正文错误", "分隔符错误", "纠错流 B", "最终错误字节"), errors),
        ("已知基础字和此前字形后的条件预测", ("配置", "字符数", "字形有歧义", "逐组常见字基线",
           "全部命中", "正文命中", "仅歧义处", "猜错字数", "字形流 B", "提示或掩码 B", "分组"), forms),
        ("成对提示 · 已知基础字时的命中率和完整字形开销", ("配置","配对数","事件成立数",
           "提示和历史直接确定的位置","提示前","提示后","分组掩码 B","成对提示 B","剩余码流 B","合计 B"),pair_stats),
        ("存储明细 · 字节", ("配置", "权重合计", "锚点", "提示或表", "交错流或原数据", "纠错", "重排索引", "字形", "词组表",
                          "词表及元数据" if normalized else "分隔符及元数据", "总计"), storage),
        ("正文或提示流的条件编码成本估计 · 仅用于分析当前模型", ("配置", "字符类别", "字符数", "位/字符",
                                                "估算 MB", "估算占比"), attribution),
        ("吞吐 · 原文 MB/s", ("配置", "推理批量", "编码", "预测阶段", "完整恢复", "含启动恢复",
                            "推理峰值 MiB", "次数", "核验文件数"), speed),
        ("字符模型的训练和部署", ("配置", "参数量", "轮数", "每卡批量", "训练 MB/s", "训练峰值 MiB",
                     "权重", "运算", "纠错方式", "含微调秒数"), training),
        ("保留数据的压缩模型与两阶段合计", ("配置", "总参数量", "熵模型参数量", "轮数", "训练 MB/s",
                             "峰值 MiB", "精度", "位/保留字符", "熵模型权重 B", "字符权重 B"), streams),
        ("CPU 在线权重容量 · 按模型所分配的浮点系数计，含未访问行，不含计数缓存",
         ("配置","概率混合","词向量与分类","门控递归","字形模型","高位模型","归档中的在线权重 B"), buffers),
        ("在线压缩模型 · 内存中的自适应状态从空白开始", ("配置", "在线配置", "Transformer 参数量",
                              "在线权重存储 B", "编码符号数", "在线首选命中", "在线编码秒", "在线恢复秒",
                              "单卡编码显存 MiB", "单卡恢复显存 MiB", "哈希位数", "学习率 × 10000", "特征掩码"), adaptive),
        ("逐路 Transformer 训练与预测 · 耗时含回放，新符号数仅计一次",
         ("配置","模型","初始占比","参数量","下一符号命中","秒","新符号/秒","原文 MB/s","显存 MiB"), networks)]
    content = "".join(f"<h3>{title}</h3><div>{html_table(headers, rows)}</div>"
                      for title, headers, rows in blocks if rows)
    target = results[0][1]["encode"]
    description = (f'以归并后的 {target["source_bytes"]:,} 字节为最终文本。占位符保留，不存原始分隔符。'
                   if target["spec"].get("normalized_target") else "以完整原始目录为最终输出。")
    return ("<!doctype html><meta charset='utf-8'><title>全文重建对照</title>"
            "<style>body{font:14px system-ui;color:#172235}table{border-collapse:collapse;width:100%}"
            "td,th{padding:8px;text-align:right;white-space:nowrap;border-bottom:1px solid #ccc}"
            "th{background:#edf1f7}th:first-child,td:first-child{text-align:left}div{overflow:auto}"
            "tbody tr:nth-child(even){background:#f7f9fb}</style>"
            f"<h2>同语料全文重建</h2><p>{description}命中率统计纠错前全部待预测位置，正文排除分隔符。"
            "位置从 0 编号。仅锚点模型只预测奇数位，不把偶数位计为命中。全字符模型已存每个词表 ID 的低位。"
            "记忆表包含大量单次出现的上下文。</p>"
            + ("<p>字形预测使用基础字全文。无歧义位置已由主码流确定。逐组常见字基线对每个基础字选全语料最常见的写法。"
               "分组长度为负时先解每组一个锚点，统计包含锚点预测本身。正值表示额外保存每组多数写法，已计入字形存储。"
               "按字分组会先解出掩码指定的字形，其他位置可以利用两侧已恢复的写法。0 或空白表示按原序逐个解出。</p>" if forms else "")
            + ("<p>对首轮中成对的二选一位置，先预测第一处较少可能的写法类别，再编码两处是否都属于该类别。"
               "提示后的准确率包含提示和历史直接确定的位置。提示前、后均已知基础字全文。</p>" if pair_stats else "")
            + ("<p>多模型的编码耗时累加各路完整训练和后处理，去除等待训练输出的时间。多卡解码计并行实耗。"
               "单卡显存取各路的最高值，吞吐表列出各解码进程的合计采样峰值。"
               "初始占比用于第一词表内两路模型，随已解位更新。双词表的相对权重另存于主码流。</p>"
               if any("online_models" in row["encode"] for _,row in results) else "")
            + ("<p>按实际编码概率累计 −log₂ p。混合词组按整体计费。分组不含元数据、字形和其他附加段，"
               "也未计入算术编码舍入。实际大小以存储明细为准。这些数值不能用作理论下界。</p>" if attribution else "")
            + "<p>全字符模型的命中率在提示流解出后计算。锚点数据包括高位和低位。有单独的因果预测阶段时，预测吞吐包含两个阶段。低位重排表计入词表及元数据。</p>"
            "<p>交错流合并存放锚点与提示或记忆表。预测阶段含结果回传，rANS 组还含概率编码或解码。"
            "完整恢复含读档、校验和写出。训练速度按实际训练文本计。各次均已独立进程恢复并逐文件比较。</p>"
            "<p>在线首选命中指按历史符号推断下一个符号的准确率。它和低位提示已给出的命中率口径不同。"
            "在线模型显存为 NVML 每 0.5 秒采样，其他 PyTorch 指标为分配峰值。CPU 混合不占 GPU。</p>"
            + content)


def staged_input(args):
    """Bind previously timed encoding to exactly this archive. No decoder state is reused."""
    from bridge_codec import load_archive, unpack
    staged = json.loads(args.resume_encoding.read_text(encoding="utf-8"))
    if staged.get("stage") != "encoded-unverified":
        raise ValueError("Expected a pending --encode-only report")
    packed = staged["encode"]
    if sha256(args.archive.read_bytes()).hexdigest() != packed.get("archive_sha256"):
        raise ValueError("The encoded archive changed after staging")
    spec, parts = load_archive(args.archive)
    sizes = {k:len(v) for k,v in parts.items()}
    sizes["header"] = args.archive.stat().st_size - sum(sizes.values())
    manifest = json.loads(unpack(parts["manifest"]))
    if (spec != packed["spec"] or sizes != packed["segments"]
            or manifest["bytes"] != packed["source_bytes"]
            or manifest["sha256"] != packed["source_sha256"]
            or spec.get("normalized_target",False) != args.normalized
            or (args.normalized and manifest.get("marker",args.marker_codepoint)!=args.marker_codepoint)):
        raise ValueError("The staged settings, target or byte counts do not match")
    return packed


def benchmark(args, options):
    if (args.repack or args.resume_encoding) and (options or args.checkpoint or args.weight_plan or args.stream_checkpoint):
        raise ValueError("Use saved model and codec settings for a repack or staged decode")
    if args.checkpoint:
        options.extend(("--checkpoint", str(args.checkpoint)))
    if args.weight_plan:
        options.extend(("--weight-plan", str(args.weight_plan)))
    if args.stream_checkpoint:
        options.extend(("--stream-checkpoint", str(args.stream_checkpoint)))
    if args.normalized:
        options.extend(("--normalized", "--marker-codepoint", str(args.marker_codepoint)))
    if args.form_preview:
        options.append("--form-preview")
    if args.native:
        options.append("--native")
    options.extend(("--threads", str(args.threads)))
    if args.resume_encoding:
        packed = staged_input(args)
    elif args.repack:
        packed = run_codec("repack", *args.repack, args.archive)
        if packed["spec"].get("normalized_target",False) != args.normalized:
            raise ValueError("Use the same normalization flag as the original encoder")
    else:
        packed = run_codec("encode", args.source, args.archive, *options)
    if args.archive.stat().st_size != packed["archive_bytes"]:
        raise ValueError("The reported archive size differs from disk")
    packed["archive_sha256"] = sha256(args.archive.read_bytes()).hexdigest()
    if args.encode_only:
        with args.report.open("x", encoding="utf-8") as f:
            json.dump({"stage": "encoded-unverified", "encode": packed}, f, indent=2)
        return None
    runs = []
    for index in range(args.repeats):
        with TemporaryDirectory(dir=args.temp_dir) as temp:
            recovered = Path(temp) / "restored"
            weights = Path(temp) / "snapshots"
            save = getattr(args, "save_models", None) if index == 0 else None
            decoded = run_codec("decode", args.archive.resolve(), recovered.resolve(), "--samples", 6 if index == 0 else 0,
                                "--threads", args.threads, *(["--native"] if args.native else []),
                                *(["--save-models", weights.resolve()] if save else []),
                                *(["--form-preview"] if args.form_preview or packed.get("spelling") else []),
                                *(["--fast-utf8"] if args.fast_utf8 else []), decoder=args.decoder)
            verification = compare(args.source, recovered)
            if not (verification["sha256"] == packed["source_sha256"] == decoded["sha256"]):
                raise ValueError("SHA-256 mismatch")
            if (decoded.get("correct") != packed.get("correct")
                    or (packed.get("spelling") and decoded.get("spelling") != packed["spelling"])
                    or (packed.get("branch_quality") and decoded.get("branch_quality")!=packed["branch_quality"])
                    or decoded.get("online_hits") != packed.get("online_hits")
                    or decoded.get("peer_hits") != packed.get("peer_hits")
                    or decoded.get("tree_hits") != packed.get("tree_hits")
                    or decoded.get("prediction_sha256") != packed.get("prediction_sha256")):
                raise ValueError("Encoder and decoder differ before corrections")
            if save and weights.is_dir():
                save.parent.mkdir(parents=True,exist_ok=True)
                if save.exists():
                    raise FileExistsError(save)
                shutil.move(weights,save)
            if decoded.get("samples"):
                samples = samples_html(args.source, recovered, decoded["samples"],
                                       whole=packed["spec"]["layout"] == "all-codes",
                                       keep=packed["spec"].get("keep_separators", False),
                                       spec=packed["spec"],
                                       marker=args.marker_codepoint if args.normalized else None)
                args.report.with_suffix(".samples.html").write_text(samples, encoding="utf-8", errors="replace")
            runs.append(decoded)
    result = dict(encode=packed, decode=runs[0], verification=verification,
                  decode_MB_s=median(row["MB_s"] for row in runs),
                  process_decode_MB_s=packed["source_bytes"] / median(row["process_seconds"] for row in runs) / 1e6,
                  trials=[{k: v for k, v in row.items() if k != "samples"} for row in runs])
    if "inference_MB_s" in runs[0]:
        result["inference_MB_s"] = median(row["inference_MB_s"] for row in runs)
    args.report.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("archive", type=Path)
    parser.add_argument("report", type=Path)
    parser.add_argument("--temp-dir", type=Path)
    parser.add_argument("--save-models",type=Path,help="export final Transformer coefficients on the first full decode")
    parser.add_argument("--decoder",type=Path,
                        help="restore using the extracted decoder package and its own working directory")
    stages = parser.add_mutually_exclusive_group()
    stages.add_argument("--encode-only", action="store_true",
                        help="write pending encoder statistics only, no success claim or publication")
    stages.add_argument("--resume-encoding", type=Path,
                        help="use a pending encoder report and a fresh decoder, verify before publishing")
    parser.add_argument("--repack", type=Path, nargs=2, metavar=("BASE", "REPORT"),
                        help="apply lossless compact coding to a verified archive and decode afresh")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--weight-plan", type=Path)
    parser.add_argument("--stream-checkpoint", type=Path)
    parser.add_argument("--normalized", action="store_true")
    parser.add_argument("--marker-codepoint", type=int, default=30)
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--native", action="store_true")
    parser.add_argument("--fast-utf8", action="store_true")
    parser.add_argument("--form-preview", action="store_true")
    parser.add_argument("--publish", action="store_true")
    parser.add_argument("--run-id")
    parser.add_argument("--step", type=int, default=1)
    parser.add_argument("--project", default="Interesting")
    parser.add_argument("--workspace", default="pang_cream")
    args, options = parser.parse_known_args()
    if args.decoder:
        if args.encode_only or not all((args.decoder/k).is_file() for k in ("bridge_codec.py","SHA256SUMS")):
            parser.error("Use --decoder with an extracted package at verification time")
        subprocess.run(["sha256sum","--quiet","-c","SHA256SUMS"],check=True,cwd=args.decoder)
        if args.decoder.resolve().is_relative_to(args.source.resolve()):
            parser.error("Keep the decoder outside the source tree")
    if args.repack and (args.encode_only or args.resume_encoding):
        parser.error("Do not combine a repack with staged coding")
    if args.encode_only and (args.publish or args.report.exists() or args.archive.exists()):
        parser.error("Choose fresh paths for --encode-only and publish at validation time")
    if args.repeats < 1 or args.report.suffix != ".json":
        parser.error("Use positive repeats and a .json report path")
    written = [args.archive, args.report, args.report.with_suffix(".html"),
               args.report.with_suffix(".samples.html")]
    paths = [p.resolve() for p in written]
    if args.save_models:
        dest=args.save_models.resolve()
        if (args.encode_only or dest.exists() or args.save_models.is_symlink()
                or any(p.is_relative_to(dest) or dest.is_relative_to(p) for p in paths)
                or (args.decoder and dest.is_relative_to(args.decoder.resolve()))):
            parser.error("Use a separate, new snapshot directory at decode time")
        paths.append(dest)
    if args.resume_encoding and args.resume_encoding.resolve() in paths:
        parser.error("Keep the pending encoder report separate from the final report")
    if args.repack and any(p.resolve() in paths for p in args.repack):
        parser.error("Choose distinct paths for the new archive and reports")
    if len(set(paths)) != len(paths) or any(p and p.resolve() in paths
                                           for p in (args.checkpoint, args.weight_plan, args.stream_checkpoint)):
        parser.error("Use distinct paths for the archive, reports, and checkpoint")
    if args.temp_dir:
        paths.append(args.temp_dir.resolve())
    if any(path.is_relative_to(args.source.resolve()) for path in paths):
        parser.error("Write the archive, temporary directories and reports outside the source")
    args.report.parent.mkdir(parents=True, exist_ok=True)
    result = benchmark(args, options)
    if args.encode_only:
        print(f"Encoded only, awaiting full verification. Staged at {args.report}", flush=True)
        return
    summary = args.report.with_suffix(".html")
    summary.write_text(summary_html([(args.report.stem, result)]), encoding="utf-8")
    print(json.dumps(dict(name=args.report.stem, archive=result["encode"]["archive_bytes"],
                          accuracy=result["encode"].get("accuracy"), body=result["encode"].get("body_accuracy"),
                          decode_MB_s=result["decode_MB_s"], verified=result["verification"])), flush=True)
    if args.publish:
        import swanlab

        run = swanlab.init(workspace=args.workspace, project=args.project, id=args.run_id,
                           resume="must" if args.run_id else None,
                           experiment_name=None if args.run_id else args.report.stem,
                           mode="cloud", log_dir="work/logs/swanlab")
        media = {"results/归档与恢复": swanlab.Html(summary)}
        media_step=args.step
        packed=result["encode"]
        if packed.get("branch_curve") and not packed.get("online_models"):
            for step,row in enumerate(packed["branch_curve"],start=1):
                run.log({"train/loss":row["loss"],"train/acc":row["acc"]},step=step)
            media_step=max(media_step,len(packed["branch_curve"])+1)
        if result["decode"].get("samples"):
            media["restored/原文预测恢复对照"] = swanlab.Html(args.report.with_suffix(".samples.html"))
        run.log(media, step=media_step)
        run.finish()


if __name__ == "__main__":
    main()
