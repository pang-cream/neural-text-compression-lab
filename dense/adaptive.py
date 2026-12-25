"""Adaptive coding for the complete character stream, with no saved model weights."""
from hashlib import sha256
import json
import lzma
import os
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory
import time

import numpy as np

from dense.ordering import arrange, make_index
from dense.tokens import prefix_encode, prefix_decode, undo_lanes
from online_payload import NNCP, PROFILES, ROOT, binary_signature, command

BUILD = ROOT / "work" / "build"
LOG = ROOT / "work" / "logs" / "benchmark" / "dense"


def implementation(info):
    features = info.get("features", 0)
    if info.get("mixer") in ("score","lstm"):
        return "_"+info["mixer"]
    if info.get("peer"):
        return "_duet"
    if features >= 1 << 29:
        return "_retrieval"
    if features >= 1 << 28:
        return "_fields"
    if features >= 1 << 27:
        return "_continuation"
    if features >= 8388608:
        return "_blend"
    if features >= 1048576:
        return "_cache"
    if features >= 2048:
        return "_fusion"
    if features >= 512 or info.get("memory", 0) > 29:
        return "_radix"
    if features >= 128:
        return "_history"
    return "_plus" if features else ""


def program(info):
    return "nncp" + (implementation(info) or ("_mix" if info["mix"] else "_trace"))


def signature(name):
    return binary_signature(name)


def pipeline_clock(paths, report, finished):
    """Wall time includes overlap, waits and all passes from source to archive.

    For older runs, two independent file timestamps must agree before
    estimating the starting time of a still-live producer.
    """
    start=[]
    approximate=False
    for directory in paths:
        if directory is None:
            continue
        complete=directory/"complete.json"
        state=json.loads(complete.read_text())
        when=state.get("started_at")
        if when is None:
            when=complete.stat().st_mtime-state["seconds"]
            t=(directory/"config.json").stat().st_mtime-state["prepare_seconds"]
            if abs(when-t)>2:
                return
            approximate=True
        if finished-when<state["seconds"]-.01:
            return
        start.append(when)
    if start:
        elapsed=finished-min(start)
        report.update(pipeline_seconds=elapsed,pipeline_estimated_start=approximate,
                      pipeline_MB_s=report["source_bytes"]/elapsed/1e6)


def symbol_classes(vocab, marker_id, size):
    """Derive deterministic context types from the archive, never from uncoded text."""
    t = np.full(size, 15, dtype="u1")
    direct = size - (128 if size == 256 else 64)
    for i, cp in enumerate(vocab[:direct]):
        ch = chr(int(cp))
        if i == marker_id:
            kind = 0
        elif '0' <= ch <= '9':
            kind = 1
        elif 'A' <= ch <= 'Z':
            kind = 2
        elif 'a' <= ch <= 'z':
            kind = 3
        elif ch in "年月日":
            kind = 5 + "年月日".index(ch)
        elif ch in "零〇一二三四五六七八九十百千万亿":
            kind = 8
        elif ch in "第公元至年代時分秒":
            kind = 9
        elif 0x3400 <= cp <= 0x9fff or 0x20000 <= cp <= 0x323af:
            kind = 4
        else:
            kind = 10 if cp <= 127 else 11
        t[i] = kind
    return t.tobytes()


def prepare_classes(info, folder, spec, parts):
    if info.get("features", 0) & (1 << 28):
        from dense.compact import vocab_array
        if "phrases" in spec or spec.get("mode") != "tokens":
            raise ValueError("Typed contexts require direct characters")
        vocab = vocab_array(spec, parts)[:spec.get("bases", spec["symbols"])]
        classes = symbol_classes(vocab, spec["marker_id"], 1 << info["depth"])
        (folder / "types.bin").write_bytes(classes)


def environment(info, folder=None):
    env = dict(BRG_LANES="64", BRG_MEMORY=str(info["memory"]), BRG_RATE=str(info["rate"]),
               BRG_FEATURES=str(info.get("features",0)))
    if info.get("features", 0) & (1 << 28):
        env["BRG_DIRECT_CLASSES"] = str(folder / "types.bin")
    if info.get("peer"):
        env["BRG_PRIMARY_PERCENT"] = str(info["peer"]["primary_percent"])
    return env


def cpu_stream(content, mode, info, report, folder, costs=False):
    """Single causal CPU history. No auxiliary file is opened on decode."""
    path = BUILD / ("context" + implementation(info))
    if not path.is_file():
        raise RuntimeError(f"Build the context coder with make work/build/{path.name}")
    src, dest = folder / "input", folder / "output"
    src.write_bytes(content)
    cmd = [str(path), mode, str(src), str(dest), str(info["count"]), str(info["depth"]),
           "1", str(info["memory"]), str(info["rate"])]
    log = LOG / f"context-{mode}-{time.time_ns()}.log"
    env = dict(os.environ)
    env.pop("BRG_PREDICTIONS", None)
    env.pop("BRG_COST_PATH", None)
    if costs and mode == "c":
        env["BRG_COST_PATH"] = str(folder / "costs")
    env.update(environment(info, folder))
    with log.open("wb") as out:
        subprocess.run(cmd, env=env, cwd=folder, stdout=out, stderr=out, check=True)
    report.update(context_log=log.name)
    return dest.read_bytes()


def reuse_encoder(scratch, info, raw, report, folder, costs=False, peer=None, follow=False):
    """Retain the mixed payload only after verifying each ordinary stream."""
    from dense.prepare import inspect
    log = LOG / f"replay-{time.time_ns()}.log"
    tool = str(BUILD / ("replay" + implementation(info)))
    env = dict(os.environ, **environment(info, folder))
    for k in ("BRG_COST_PATH","BRG_PEER_TRACE","BRG_TRACE","BRG_PREDICTIONS"):
        env.pop(k,None)
    paths = [scratch] if peer is None else [scratch,peer]
    states = []
    configs=[]
    checks=[]
    expected=sha256(raw).hexdigest()
    for i, source in enumerate(paths):
        state=json.loads((source/"config.json").read_text())
        profile=info["profile"] if not i else info["peer"]["profile"]
        if (state["signature"] != binary_signature("nncp_trace", i)
                or state["options"] != command(profile, 1 << info["depth"])
                or state["profile"]!=profile or state["symbol_sha256"]!=expected
                or state["online_tokens"]!=info["count"]):
            raise ValueError("Trace does not match this symbol stream, GPU and model")
        configs.append(state)
        checks.append(source/"complete.json")
        if not follow and not checks[-1].exists():
            raise ValueError("Use a completed trace or enable --follow-trace")
    mixed=folder/"mix"
    with log.open("wb") as out:
        if info["mix"]:
            cmd = [tool, str(scratch/"trace.bin"), str(scratch/"output.bin"), str(mixed),
                   str(info["count"]), "follow" if follow else "mix"]
            mix_env=env.copy()
            if peer is not None:
                mix_env["BRG_PEER_TRACE"] = str(peer/"trace.bin")
            if costs:
                mix_env["BRG_COST_PATH"] = str(folder / "costs")
            subprocess.run(cmd, cwd=folder, env=mix_env, stdout=out, stderr=out, check=True)
        if follow:
            timer=time.perf_counter()
            match=re.search(r"trace_idle_s=([0-9.]+)",log.read_text())
            if not match:
                raise RuntimeError("Rebuild the replay tool for pipelined mixing")
            while not all(p.exists() and p.read_bytes().endswith(b"\n") for p in checks):
                if time.perf_counter()-timer>180:
                    raise ValueError("The training process did not confirm the probability trace")
                time.sleep(.25)
            report["trace_wait_seconds"]=float(match[1])+time.perf_counter()-timer
        for index, source in enumerate(paths):
            state = json.loads(checks[index].read_text())
            original = source/"output.bin"
            if (any(state.get(k)!=v for k,v in configs[index].items())
                    or state["stream_sha256"] != sha256(original.read_bytes()).hexdigest()
                    or state["header"] != inspect(source, state)):
                raise ValueError("Use a completed trace for these symbols, GPU and model")
            states.append(state)
            dest = folder / f"plain{index}"
            if costs and not info["mix"]:
                env["BRG_COST_PATH"] = str(folder / "costs")
            cmd = [tool, str(source/"trace.bin"), str(original), str(dest),str(info["count"]), "plain"]
            subprocess.run(cmd, cwd=folder, env=env, stdout=out, stderr=out, check=True)
            if dest.read_bytes() != original.read_bytes():
                raise ValueError("Cached probabilities did not reproduce the original stream")
    if info["mix"]:
        dest=mixed
    report.update({k:v for k,v in states[0].items() if k.startswith("online_")})
    report["trace_seconds"] = sum(s["seconds"] for s in states)
    report["plain_payload_bytes"] = states[0]["ordinary_bytes"]
    report["trace_work_bytes"] = sum((p/"trace.bin").stat().st_size for p in paths)
    report["replay_log"] = log.name
    if peer is None:
        return dest.read_bytes()
    from dense.duet import attach
    # Account for both runs in full, even when the GPUs had overlapping work.
    report["online_models"] = [
        {k:v for k,v in s.items() if k.startswith("online_") or k in ("seconds","profile")}
        for s in states]
    report["peer_hits"] = states[1]["online_hits"]
    for k in ("online_params", "online_seconds"):
        report[k] = sum(s[k] for s in states)
    if all("online_peak_MiB" in s for s in states):
        peaks = [s["online_peak_MiB"] for s in states]
        report.update(online_card_peaks_MiB=peaks, online_peak_MiB=max(peaks),
                      online_processes_MiB=sum(s["online_processes_MiB"] for s in states))
    with (peer/"output.bin").open("rb") as f:
        header = f.read(states[1]["header"])
    report["peer_framing_bytes"] = 2+len(header)
    return attach(header,dest.read_bytes())


def encode(args, spec, parts, raw, ids, report):
    scratch = args.use_trace
    if scratch and args.articles:
        raise ValueError("The trace already includes its article index")
    online = args.payload_codec == "nncp"
    if scratch:
        scratch = scratch.resolve()
        index = (scratch / "order.bin").read_bytes()
    elif getattr(args,"prepared_order",None):
        index=args.prepared_order
    else:
        index = make_index(ids, raw, args.articles) if args.articles else b""
    LOG.mkdir(exist_ok=True, parents=True)
    if index:
        parts["order"] = lzma.compress(index)
    seq = arrange(ids,index)
    if args.reverse:
        seq = seq[::-1]
        spec["reverse"] = True
    if args.phrases:
        from dense.phrases import learn, expand
        if scratch:
            # The timed encoder has already learned the complete dictionary.
            # Reproduce it to check that no different input was substituted.
            cached = (scratch / "phrases.bin").read_bytes()
        phrases, rules = learn(seq, spec.get("bases", spec["symbols"]), args.phrases,
                               args.direct_symbols, args.phrase_score, args.order_policy=="cluster")
        if (scratch and cached != rules) or not np.array_equal(expand(phrases,rules,len(seq)),seq):
            raise ValueError("Inconsistent phrase dictionary")
        seq = phrases
        parts["phrases"] = rules
        spec.update(phrases=args.phrases, phrase_score=args.phrase_score,
                    order_policy=args.order_policy)
    codes = prefix_encode(seq, args.direct_symbols)
    if not np.array_equal(prefix_decode(codes, args.direct_symbols), seq):
        raise ValueError("Non-invertible symbol stream")
    info = dict(count=len(codes), depth=args.direct_symbols.bit_length()-1,
                mix=not args.no_mix, memory=args.mix_memory, rate=args.mix_rate)
    if args.mixer!="classic":
        info["mixer"]=args.mixer
    if args.features:
        info["features"] = args.features
    spec["adaptive"] = info
    spec["layout"] = "direct"
    data = codes.astype(">u2" if online else "<u2").tobytes()
    info["symbol_sha256"] = sha256(data).hexdigest()
    start = time.perf_counter()
    with TemporaryDirectory(dir=BUILD, prefix="adaptive-c-") as tmp:
        folder = Path(tmp)
        prepare_classes(info, folder, spec, parts)
        if args.stack_policy:
            from dense.stack import encode as encode_stack
            if online:
                info["profile"]=args.online_profile
            payload=encode_stack(args,spec,parts,info,folder,codes,report)
        elif not online:
            payload = cpu_stream(data, "c", info, report, folder, args.bit_budget)
        else:
            info["profile"] = args.online_profile
            peer = args.peer_trace.resolve() if args.peer_trace else None
            if peer:
                from dense.duet import configure
                companion = json.loads((peer / "config.json").read_text())
                info["peer"] = configure(info, companion["profile"], args.primary_percent)
            info["signature"] = signature(program(info))
            if scratch:
                payload = reuse_encoder(scratch, info, data, report, folder, args.bit_budget, peer,
                                        args.follow_trace)
            else:
                from dense.prepare import run_backend
                log = LOG / f"direct-c-{time.time_ns()}.log"
                output = run_backend(data, "c", program(info), folder, log, report,
                                     command(info["profile"],args.direct_symbols),environment(info, folder))
                payload = output.read_bytes()
                report["online_seconds"] = time.perf_counter()-start
        if args.bit_budget:
            from dense.budget import summarize
            cutoff = 128 if args.direct_symbols == 256 else args.direct_symbols-64
            report["bit_budget"] = summarize(
                folder / "costs", raw, args.marker_codepoint, seq, index, args.reverse, len(payload),
                direct=cutoff, interleaved=PROFILES[info["profile"]][2] if online else 0,
                phrases=parts.get("phrases"))
    parts["tokens"] = payload
    info["payload_sha256"] = sha256(payload).hexdigest()
    report.update(context_seconds=time.perf_counter()-start+report.get("trace_seconds",0)
                  -report.get("trace_wait_seconds",0),
                  stream_bits_per_token=len(payload)*8/len(ids))


def decode(args, spec, parts, report):
    info = spec["adaptive"]
    payload = parts["tokens"]
    online = spec["payload_codec"] == "nncp"
    minimum = (spec["tokens"]+31)//32 if "phrases" in spec else spec["tokens"]
    if (not 8 <= info["depth"] <= 13 or not minimum <= info["count"] <= spec["tokens"]*2
            or not 15 <= info["memory"] <= 31 or not 1 <= info["rate"] <= 500
            or sha256(payload).hexdigest() != info["payload_sha256"]):
        raise ValueError("Invalid adaptive stream or digest")
    LOG.mkdir(exist_ok=True, parents=True)
    predictions = None
    start = time.perf_counter()
    with TemporaryDirectory(dir=BUILD, prefix="adaptive-d-") as tmp:
        folder = Path(tmp)
        prepare_classes(info, folder, spec, parts)
        if "stack" in info:
            from dense.stack import decode as decode_stack
            data,predictions=decode_stack(args,spec,parts,info,folder,report)
        elif not online:
            data = cpu_stream(payload, "d", info, report, folder)
        else:
            from dense.prepare import run_backend
            name = program(info)
            if signature(name) != info["signature"]:
                raise ValueError("The online coder requires the same NNCP build and GPU")
            log = LOG / f"direct-d-{time.time_ns()}.log"
            env = environment(info, folder)
            if args.samples:
                env["BRG_PREDICTIONS"] = str(folder / "pred.bin")
            if info.get("peer"):
                from dense.duet import run_pair
                output = run_pair(payload, info, folder, log, report, env)
            else:
                output = run_backend(payload, "d", name, folder, log, report, extra=env)
            data = output.read_bytes()
            report["online_seconds"] = time.perf_counter()-start
            if args.samples:
                guesses = np.fromfile(folder / "pred.bin", dtype="<u2")
                if len(guesses) != info["count"]:
                    raise ValueError("Incomplete prediction diagnostics")
                predictions = undo_lanes(guesses, PROFILES[info["profile"]][2])
    report["context_seconds"] = time.perf_counter()-start
    if len(data) != info["count"]*2 or sha256(data).hexdigest() != info["symbol_sha256"]:
        raise ValueError("Adaptive symbol checksum mismatch")
    values = np.frombuffer(data, ">u2" if online else "<u2").astype("<u2",copy=False)
    if predictions is None:
        ids = prefix_decode(values, 1 << info["depth"])
    else:
        ids, predictions = prefix_decode(values, 1 << info["depth"], predictions)
        if "phrases" not in spec:
            predictions[predictions >= spec.get("bases",spec["symbols"])] = spec["symbols"]
    words = None
    if "phrases" in spec:
        from dense.phrases import expand, predicted_words
        codes = ids
        ids = expand(codes,parts["phrases"],spec["tokens"])
        if predictions is not None:
            predictions, words = predicted_words(codes,predictions,parts["phrases"],len(ids))
    from dense.compact import index_bytes
    index = index_bytes(spec,parts)
    if spec.get("reverse"):
        ids = np.ascontiguousarray(ids[::-1])
        if predictions is not None:
            predictions = predictions[::-1]
    if predictions is not None:
        predictions = arrange(predictions, index, inverse=True)
        if words is not None:
            predictions = (predictions, words)
    if "_other_guesses" in report:
        if "phrases" in spec:
            raise ValueError("The auxiliary predictions require single characters")
        for i,guesses in enumerate(report["_other_guesses"]):
            _,preview = prefix_decode(values, 1 << info["depth"], guesses)
            preview[preview >= spec.get("bases",spec["symbols"])] = spec["symbols"]
            if spec.get("reverse"):
                preview = preview[::-1]
            report["_other_guesses"][i] = arrange(preview,index,inverse=True)
    return arrange(ids, index, inverse=True), predictions
