"""Lossless bits-back mixing of two differently numbered character trees.

Each branch is replayable from the same past. An encoder-only temporary path
contains the branch probabilities of the true ID. Decoding never reads one.
Only the counted permutation, lane-start flags, optional NNCP headers, rANS
state, group priors and entropy data accompany the rest of the archive.
"""
from contextlib import ExitStack
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import socket
import struct
import subprocess
import time

import numpy as np

from dense.compact import pack_values, unpack_values, small_blob, read_blob
from dense.tokens import undo_lanes
from online_payload import NNCP, PROFILES, ROOT, binary_signature, command, cuda_device

BUILD=ROOT/"work"/"build"
LOG=ROOT/"work"/"logs"/"benchmark"/"dense"


def program(info):
    options=info["stack"]
    multi="extra_policies" in options
    name="ensemble" if multi else "stack"
    if "mlp" in options:
        if options["mlp"]!=(256 if multi else 128):
            raise ValueError("Unknown feed-forward mixer")
        name+="_mlp"
    return BUILD/name


def branch_quality(paths,info,report,training=False):
    """Combine per-tree counters. The primary training series is never stored in BRG."""
    k=2+len(info["stack"].get("extra_policies",[]))
    tables=[[] for _ in range(k)]
    for index,path in enumerate(paths):
        raw=path.read_text(errors="replace")
        for tree,n,hits,cost in re.findall(
                r"branch=(\d+) symbols=(\d+) greedy_hits=(\d+) nll=([0-9.]+)",raw):
            branch=index if len(paths)>1 else int(tree)
            tables[branch].append((int(n),int(hits),float(cost)))
    if not any(tables):
        return  # initial release without per-tree log records
    count=info["count"]
    summaries=[]
    for i,table in enumerate(tables):
        prev=correct=loss=0
        for n,hits,cost in table:
            if not prev<n<=count or not 0<=hits-correct<=n-prev or not loss<=cost:
                raise ValueError("Invalid tree metric sequence")
            if training and i==0:
                report.setdefault("branch_curve",[]).append(
                    dict(end=n,count=n-prev,acc=(hits-correct)/(n-prev),loss=(cost-loss)/(n-prev)))
            prev,correct,loss=n,hits,cost
        if prev!=count:
            raise ValueError("Incomplete vocabulary metrics")
        summaries.append(dict(hits=correct,acc=correct/count,loss=loss/count))
    report["branch_quality"]=summaries


def encode_map(primary, secondary, bases, size):
    """Only the frequent code words move. Escape codes and tails stay fixed."""
    n=min(bases,size-64)
    if not np.array_equal(primary[n:bases],secondary[n:bases]):
        raise ValueError("The escape vocabulary changed")
    to={int(c):i for i,c in enumerate(secondary[:n])}
    return pack_values(np.array([to[int(c)] for c in primary[:n]],dtype="<u2"))


def boundaries(codes, size, block):
    # A block is divided into 64 contiguous lanes and visited a column at a time.
    # The previous lane's final symbol may not yet be available at its start.
    n=len(codes)
    offsets=np.arange(0,n,block,dtype=np.int64)
    k,r=np.divmod(np.minimum(block,n-offsets),64)
    columns=np.arange(64)
    starts=offsets[:,None]+k[:,None]*columns+np.minimum(r[:,None],columns)
    flags=(starts>0)&(starts<n)&(codes[starts-1]>=size-64)
    return flags.astype("u1").ravel()


def resources(folder, spec, parts, info, block, codes=None):
    size=1<<info["depth"]
    n=min(spec.get("bases",spec["symbols"]),size-64)
    mapping=np.arange(size,dtype="<u2")
    mapping[:n]=unpack_values(parts["tree_map"],n)
    if not np.array_equal(np.sort(mapping[:n]),np.arange(n)):
        raise ValueError("Invalid tree permutation")
    types=np.fromfile(folder/"types.bin",dtype="u1")
    if len(types)!=size:
        raise ValueError("Incomplete vocabulary types")
    other=np.empty_like(types)
    other[mapping]=types
    types.tofile(folder/"first.types")
    other.tofile(folder/"second.types")
    flags=b""
    if block:
        if codes is not None:
            bits=boundaries(codes,size,block)
            parts["lane_starts"]=small_blob(np.packbits(bits,bitorder="little").tobytes())
        raw=read_blob(parts["lane_starts"])
        if len(raw)!=8*((info["count"]+block-1)//block):
            raise ValueError("Incorrect lane start map size")
        flags=np.unpackbits(np.frombuffer(raw,dtype="u1"),bitorder="little").tobytes()
    (folder/"mapping").write_bytes(mapping.tobytes()+flags)
    if codes is None:
        return
    alt=mapping[codes]
    suffix=np.flatnonzero(codes>=size-64)+1
    alt[suffix]=codes[suffix]
    return alt


def environment(info, block, costs=False, follow=False):
    env={k:v for k,v in os.environ.items() if not k.startswith("BRG_")}
    return dict(env,BRG_DEPTH=str(info["depth"]),BRG_COUNT=str(info["count"]),
                BRG_MEMORY=str(info["memory"]),BRG_RATE=str(info["rate"]),
                BRG_BLOCK=str(block),BRG_COSTS=str(int(costs)),BRG_FOLLOW=str(int(follow)),
                BRG_FEATURES=str(info["features"]),BRG_LSTM=str(int(info["mixer"]=="lstm")),
                BRG_PRIMARY_PERCENT=str(info.get("peer",{}).get("primary_percent",82)))


def devices(info):
    if binary_signature("nncp_pipe")!=info["signature"]:
        raise ValueError("Use the recorded build of nncp_pipe and primary GPU")
    names=[info["signature"]["gpu"],info["peer"]["gpu"],info["stack"]["gpu"]]
    dev=[cuda_device(i) for i in range(3)]
    if names!=[v[0] for v in dev] or len(set(dev))!=3:
        raise ValueError("Select the three recorded GPU models in archive order")
    profiles=[entry["profile"] for entry in (info,info["peer"],info["stack"])]
    if (len({PROFILES[k][2] for k in profiles})!=1 or
            not 1<=info["peer"]["primary_percent"]<=99):
        raise ValueError("Incompatible model profiles")
    return [v[1] for v in dev]


def trace_configs(paths, info, digests, follow):
    configs=[]
    for i,(path, model, expected) in enumerate(zip(paths,(info,info["peer"],info["stack"]),digests,strict=True)):
        cfg=json.loads((path/"config.json").read_text())
        if (cfg["signature"]!=binary_signature("nncp_trace",i)
                or cfg["profile"]!=model["profile"]
                or cfg["options"]!=command(model["profile"],1<<info["depth"])
                or cfg["symbol_sha256"]!=expected or cfg["online_tokens"]!=info["count"]):
            raise ValueError(f"Wrong symbol stream, GPU or model for trace {i+1}")
        if not follow and not (path/"complete.json").is_file():
            raise ValueError("Wait for all three encoders or use --follow-trace")
        configs.append(cfg)
    return configs


def verify_traces(paths, configs, folder, report, env, log):
    """Recreate all three ordinary NNCP archives, byte for byte, before use."""
    from dense.prepare import inspect
    start=time.perf_counter()
    while not all((p/"complete.json").is_file() and
                  (p/"complete.json").read_bytes().endswith(b"\n") for p in paths):
        if time.perf_counter()-start>180:
            raise RuntimeError("Missing confirmation from a GPU encoder")
        time.sleep(.25)
    report["trace_wait_seconds"]+=time.perf_counter()-start
    states=[]
    header=bytearray()
    for p,cfg in zip(paths,configs,strict=True):
        state=json.loads((p/"complete.json").read_text())
        original=p/"output.bin"
        if (any(state.get(k)!=v for k,v in cfg.items()) or state["header"]!=inspect(p,state)
                or sha256(original.read_bytes()).hexdigest()!=state["stream_sha256"]):
            raise ValueError("Trace or source stream mismatch")
        check=folder/"plain"
        cmd=[str(BUILD/"replay_score"),str(p/"trace.bin"),str(original),
             str(check),str(state["online_tokens"]),"plain"]
        subprocess.run(cmd,cwd=folder,env=env,stdout=log,stderr=log,check=True)
        if check.read_bytes()!=original.read_bytes():
            raise ValueError("Trace does not reproduce the original arithmetic stream")
        info={k:v for k,v in state.items() if k.startswith("online_") or k in
              ("profile","seconds","ordinary_bytes","stream_sha256")}
        info["gpu"]=state["signature"]["gpu"]
        states.append(info)
        n=state["header"]
        with original.open("rb") as f:
            header.extend(struct.pack("<H",n))
            header.extend(f.read(n))
    report.update({k:v for k,v in states[0].items() if k.startswith("online_")})
    report.update(online_models=states,peer_hits=states[1]["online_hits"],
                  tree_hits=states[2]["online_hits"],model_framing_bytes=len(header),
                  trace_seconds=sum(t["seconds"] for t in states),
                  online_seconds=sum(t["online_seconds"] for t in states),
                  online_params=sum(t["online_params"] for t in states),
                  trace_work_bytes=sum((p/"trace.bin").stat().st_size for p in paths))
    if all("online_peak_MiB" in s for s in states):
        peaks=[s["online_peak_MiB"] for s in states]
        report.update(online_card_peaks_MiB=peaks,online_peak_MiB=max(peaks),
                      online_processes_MiB=sum(s["online_processes_MiB"] for s in states))
    return bytes(header)


def measure(folder, paths, env, report, log, helper):
    logs=[log.with_suffix(f".tree{i}.log") for i in range(2)]
    children=[]
    elapsed=[None,None]
    start=time.perf_counter()
    with ExitStack() as stack:
        try:
            for i,src in enumerate(paths):
                out=stack.enter_context(logs[i].open("wb"))
                cmd=[str(helper),"measure",str(i),*map(str,src)]
                children.append(subprocess.Popen(cmd,cwd=folder,env=env,stdout=out,stderr=out))
            while None in elapsed:
                for i,worker in enumerate(children):
                    if worker.poll() is not None and elapsed[i] is None:
                        if worker.returncode:
                            raise RuntimeError(f"Model path creation failed. Check {logs[i]}")
                        elapsed[i]=time.perf_counter()-start
                if None in elapsed:
                    time.sleep(.2)
        finally:
            for worker in children:
                if worker.poll() is None:
                    worker.terminate()
                worker.wait()
    idle=[float(re.search(r"trace_idle_s=([0-9.]+)",p.read_text())[1]) for p in logs]
    active=[max(0.,total-wait) for total,wait in zip(elapsed,idle,strict=True)]
    report.update(tree_elapsed_seconds=elapsed,tree_active_seconds=active,tree_wait_seconds=idle,
                  trace_wait_seconds=max(elapsed)-max(active),tree_logs=[p.name for p in logs],
                  tree_work_bytes=sum((folder/f"{p}.path").stat().st_size for p in ("first","second")))


def encode(args, spec, parts, info, folder, codes, report):
    online=spec["payload_codec"]=="nncp"
    info["stack"]={"policy":args.stack_policy}
    if args.lexical_mlp:
        info["stack"]["mlp"]=256 if args.extra_policy else 128
    if args.extra_policy:
        from dense.ensemble import encode as encode_many
        return encode_many(args,spec,parts,info,folder,codes,report)
    log=LOG/f"stack-c-{time.time_ns()}.log"
    block=PROFILES[info["profile"]][2] if online else 0
    alt=resources(folder,spec,parts,info,block,codes)
    if online:
        paths=[p.resolve() for p in (args.use_trace,args.peer_trace,args.stack_trace)]
        configs=[json.loads((p/"config.json").read_text()) for p in paths]
        info["peer"]=dict(profile=configs[1]["profile"],gpu=cuda_device(1)[0],
                          primary_percent=args.primary_percent)
        info["stack"].update(profile=configs[2]["profile"],gpu=cuda_device(2)[0])
        info["signature"]=binary_signature("nncp_pipe")
        devices(info)
        digests=[info["symbol_sha256"]]*2+[sha256(alt.astype(">u2")).hexdigest()]
        configs=trace_configs(paths,info,digests,args.follow_trace)
        streams=[[paths[0]/"trace.bin",paths[1]/"trace.bin"],[paths[2]/"trace.bin"]]
    else:
        codes.tofile(folder/"first.ids")
        alt.tofile(folder/"second.ids")
        streams=[["first.ids"],["second.ids"]]
    del alt
    env=environment(info,block,args.bit_budget,args.follow_trace)
    helper=program(info)
    measure(folder,streams,env,report,log,helper)
    branch_quality([LOG/s for s in report["tree_logs"]],info,report,True)
    head=b""
    with log.open("wb") as dst:
        if online:
            head=verify_traces(paths,configs,folder,report,env,dst)
        stats=subprocess.check_output([str(helper),"pack"],cwd=folder,env=env,stderr=dst)
        report["tree_costs"]=json.loads(stats)
        report["replay_log"]=log.name
    return head+(folder/"payload").read_bytes()

def peel(payload,count):
    headers=[]
    pos=0
    for _ in range(3):
        if len(payload)-pos<2:
            raise ValueError("Missing online model header")
        n,=struct.unpack_from("<H",payload,pos)
        pos+=2
        header=payload[pos:pos+n]
        if len(header)!=n or n<6 or int.from_bytes(header[-4:],"big")!=count:
            raise ValueError("Invalid model header or length")
        headers.append(header)
        pos+=n
    if len(payload)-pos<9:
        raise ValueError("Missing bits-back payload")
    return headers,payload[pos:]


def run_models(info, headers, folder, env, paths, report, save_models=False):
    """Start three fresh CUDA processes. They only receive model headers."""
    from dense.duet import monitor
    uuids=devices(info)
    outputs=[folder/f"net{i}.out" for i in range(3)]
    children=[]
    with ExitStack() as stack:
        pipes=[]
        try:
            for i,uuid in enumerate(uuids):
                a,b=socket.socketpair(socket.AF_UNIX,socket.SOCK_SEQPACKET)
                stack.enter_context(a)
                stack.enter_context(b)
                pipes.append(a)
                wd=folder/f"gpu{i}"
                wd.mkdir()
                head=wd/"header"
                head.write_bytes(headers[i])
                gpu={k:v for k,v in env.items() if not k.startswith("BRG_")}
                gpu.update(CUDA_VISIBLE_DEVICES=uuid,BRG_PIPE_FD=str(b.fileno()),
                           CUBLAS_WORKSPACE_CONFIG=":4096:8")
                if save_models:
                    gpu["BRG_EXPORT_COEFS"]="1"
                gpu["LD_LIBRARY_PATH"]=os.pathsep.join(x for x in
                    (str(NNCP),"/usr/local/cuda/lib64",gpu.get("LD_LIBRARY_PATH")) if x)
                out=stack.enter_context(paths[i].open("wb"))
                children.append(subprocess.Popen(
                    [str(NNCP/"nncp_pipe"),"--cuda","d",str(head),str(outputs[i])],
                    cwd=wd,env=gpu,stdout=out,stderr=out,pass_fds=(b.fileno(),)))
                b.close()
                env[f"BRG_FD_{i}"]=str(a.fileno())
            dst=stack.enter_context(paths[-1].open("wb"))
            children.append(subprocess.Popen(
                [str(program(info)),"decode"],cwd=folder,env=env,stdout=dst,stderr=dst,
                pass_fds=tuple(p.fileno() for p in pipes)))
            for p in pipes:
                p.close()
            monitor(children,uuids,report)
        finally:
            for child in children:
                if child.poll() is None:
                    child.terminate()
                child.wait()
    stats=[]
    for path in paths[:-1]:
        contents=path.read_text(errors="replace")
        params=re.search(r"online_parameters=(\d+)",contents)
        hits=re.search(r"online_hits=(\d+) online_symbols=(\d+)",contents)
        if not params or not hits or int(hits[2])!=info["count"]:
            raise ValueError("An online model did not process the full stream")
        stats.append(dict(params=int(params[1]),hits=int(hits[1]),log=path.name))
    report.update(online_params=sum(s["params"] for s in stats),
                  online_hits=stats[0]["hits"],online_tokens=info["count"],
                  peer_hits=stats[1]["hits"],tree_hits=stats[2]["hits"],
                  online_acc=stats[0]["hits"]/info["count"],online_log=paths[0].name,
                  online_models=stats)
    return outputs


def sampled_predictions(top,ids,other,mapping,block,report):
    """Restore lane order and vocabulary for display, before applying corrections."""
    if len(top) not in (len(ids),3*len(ids)) or np.any(top>=len(mapping)):
        raise ValueError("Invalid model predictions")
    streams=top.reshape(len(ids),-1).T
    restored=[undo_lanes(stream,block) for stream in streams]
    for guess,truth,key in zip(restored,(ids,ids,other),("online_hits","peer_hits","tree_hits")):
        if np.count_nonzero(guess==truth)!=report[key]:
            raise ValueError("Prediction file does not match reported top-1 hits")
    if len(restored)==3:
        # Suffix guesses get dropped by prefix_decode. Do not use the known
        # suffix to guess which character a predicted escape denotes.
        inverse=np.argsort(mapping).astype("<u2")
        report["_other_guesses"]=[restored[1],inverse[restored[2]]]
    return restored[0]


def decode(args,spec,parts,info,folder,report):
    if "extra_policies" in info["stack"]:
        from dense.ensemble import decode as decode_many
        return decode_many(args,spec,parts,info,folder,report)
    online=spec["payload_codec"]=="nncp"
    block=PROFILES[info["profile"]][2] if online else 0
    resources(folder,spec,parts,info,block)
    log=LOG/f"stack-d-{time.time_ns()}.log"
    report["context_log"]=log.name
    env=environment(info,block)
    env["BRG_SAMPLES"]=str(int(bool(args.samples)))
    data=parts["tokens"]
    if online:
        headers,data=peel(data,info["count"])
    (folder/"payload").write_bytes(data)
    if online:
        start=time.perf_counter()
        logs=[log.with_suffix(f".gpu{i}.log") for i in range(3)]+[log]
        outputs=run_models(info,headers,folder,env,logs,report,bool(getattr(args,"save_models",None)))
        report["online_seconds"]=time.perf_counter()-start
    else:
        with log.open("wb") as out:
            subprocess.run([str(program(info)),"decode"],cwd=folder,env=env,stdout=out,stderr=out,check=True)
    branch_quality([log],info,report)
    ids=np.fromfile(folder/"decoded.ids",dtype="<u2")
    if len(ids)!=info["count"]:
        raise ValueError("Wrong symbol count from bits-back stream")
    if not online:
        return ids.tobytes(),None
    ids=undo_lanes(ids,block)
    expected=boundaries(ids,1<<info["depth"],block)
    if not np.array_equal(expected,np.unpackbits(
            np.frombuffer(read_blob(parts["lane_starts"]),dtype="u1"),bitorder="little")):
        raise ValueError("Wrong initial state of an escape sequence")
    raw=ids.astype(">u2").tobytes()
    if any(p.read_bytes()!=raw for p in outputs[:2]):
        raise ValueError("A primary worker used another history")
    mapping=np.fromfile(folder/"mapping",dtype="<u2",count=1<<info["depth"])
    other=mapping[ids]
    suffix=np.flatnonzero(ids>=len(mapping)-64)+1
    other[suffix]=ids[suffix]
    if outputs[2].read_bytes()!=other.astype(">u2").tobytes():
        raise ValueError("The third worker used another symbol permutation")
    if getattr(args,"save_models",None):
        from dense.snapshot import collect
        t=time.perf_counter()
        collect(args.save_models,args.archive,folder,report,spec,parts,mapping,sha256(other.astype(">u2")).hexdigest())
        report["snapshot_pack_seconds"]=time.perf_counter()-t
    guesses=None
    if args.samples:
        top=np.fromfile(folder/"pred.bin",dtype="<u2")
        guesses=sampled_predictions(top,ids,other,mapping,block,report)
    return raw,guesses
