"""Two synchronized online models, one arithmetic stream and no saved weights.

The companion process receives its NNCP file header, and nothing from the
target text. Its local socket sends a probability vector and waits for the
symbol decoded by the primary. Each NNCP instance can then train on that ID.
"""
from contextlib import ExitStack
import os
import re
import socket
import struct
import subprocess

from online_payload import NNCP, PROFILES, cuda_device


def configure(info, profile, percent):
    when = PROFILES.get(profile)
    if not when or when[2] != PROFILES[info["profile"]][2]:
        raise ValueError("Online models must have identical blocking and lane order")
    if not (1 <= percent <= 99 and info["mix"] and (1 << 28) <= info.get("features",0) < (1 << 29)):
        raise ValueError("Invalid paired model settings")
    return dict(profile=profile, gpu=cuda_device(1)[0], primary_percent=percent)


def schedule(info):
    peer = info["peer"]
    primary = cuda_device()
    second = cuda_device(1)
    if (primary[1] == second[1] or primary[0] != info["signature"]["gpu"]
            or peer != configure(info, peer["profile"], peer["primary_percent"])):
        raise ValueError("Select both matching GPUs in primary, secondary order")
    return primary[1], second[1]


def attach(header, payload):
    if not 6 <= len(header) <= 65535:
        raise ValueError("Invalid peer NNCP header")
    return struct.pack("<H", len(header)) + header + payload


def split(data, count):
    if len(data)<2:
        raise ValueError("Missing length of the peer NNCP header")
    n, = struct.unpack_from("<H", data)
    if not 6 <= n < len(data)-2 or int.from_bytes(data[2+n-4:2+n],"big") != count:
        raise ValueError("Invalid peer header or symbol count")
    return data[2+n:], data[2:2+n]


def monitor(children, devices, report):
    nv = None
    try:
        import pynvml as api
        api.nvmlInit()
        handles = [api.nvmlDeviceGetHandleByUUID(d) for d in devices]
        nv = api
    except Exception as e:
        report["online_monitor_error"] = str(e)
    peaks = [0]*len(devices)
    combined = 0
    try:
        while None in [c.poll() for c in children]:
            if any(c.returncode for c in children):
                raise RuntimeError("One of the paired decoders failed")
            if nv:
                try:
                    v = [sum(p.usedGpuMemory for p in nv.nvmlDeviceGetComputeRunningProcesses(h)
                             if p.pid==c.pid and p.usedGpuMemory is not None)
                         for c,h in zip(children[:len(handles)],handles,strict=True)]
                    peaks = [max(a,b) for a,b in zip(peaks,v,strict=True)]
                    combined = max(combined,sum(v))
                except Exception as e:
                    report["online_monitor_error"] = str(e)
                    nv = None
            try:
                next(c for c in children if c.returncode is None).wait(timeout=.5)
            except subprocess.TimeoutExpired:
                pass
        if any(c.returncode for c in children):
            raise RuntimeError("Paired decoder returned a nonzero exit code")
        if combined:
            report.update(online_card_peaks_MiB=[x/2**20 for x in peaks],
                          online_peak_MiB=max(peaks)/2**20, online_processes_MiB=combined/2**20)
    finally:
        for proc in children:
            if proc.poll() is None:
                proc.terminate()
        for proc in children:
            proc.wait()


def run_pair(data, info, folder, log, report, options):
    """Recompute both probability streams. No encoder paths are accepted."""
    devices = schedule(info)
    inputs = split(data, info["count"])
    logs = (log,log.with_suffix(".peer.log"))
    outputs = (folder/"output.bin",folder/"peer.bin")
    children = []
    with ExitStack() as stack:
        pipes = socket.socketpair(socket.AF_UNIX, socket.SOCK_SEQPACKET)
        for p in pipes:
            stack.enter_context(p)
        try:
            for j,p in enumerate(pipes):
                cwd = folder / f"worker{j}"
                cwd.mkdir()
                src = cwd / "coded"
                src.write_bytes(inputs[j])
                env = dict(os.environ)
                for key in list(env):
                    if key.startswith("BRG_"):
                        del env[key]
                env.update(options)
                if j:
                    env.pop("BRG_PREDICTIONS",None)
                env.update(CUDA_VISIBLE_DEVICES=devices[j], CUBLAS_WORKSPACE_CONFIG=":4096:8",
                           BRG_PEER_FD=str(p.fileno()), BRG_SECONDARY=str(j))
                env["LD_LIBRARY_PATH"] = os.pathsep.join(x for x in (
                    str(NNCP), "/usr/local/cuda/lib64",env.get("LD_LIBRARY_PATH")) if x)
                out = stack.enter_context(logs[j].open("wb"))
                children.append(subprocess.Popen(
                    [str(NNCP/"nncp_duet"),"--cuda","d",str(src),str(outputs[j])],
                    cwd=cwd, env=env, stdout=out, stderr=out,pass_fds=(p.fileno(),)))
            for p in pipes:
                p.close()
            monitor(children, devices, report)
        except BaseException:
            for proc in children:
                if proc.poll() is None:
                    proc.terminate()
                proc.wait()
            raise
    if outputs[0].read_bytes() != outputs[1].read_bytes():
        raise ValueError("The two models did not receive the same tokens")
    stats=[]
    for path in logs:
        message=path.read_text(errors="replace")
        params=re.search(r"online_parameters=(\d+)",message)
        hits=re.search(r"online_hits=(\d+) online_symbols=(\d+)",message)
        if not params or not hits or int(hits[2])!=info["count"]:
            raise ValueError("Incomplete paired decoding")
        stats.append(dict(params=int(params[1]),hits=int(hits[1]),log=path.name))
    report.update(online_params=sum(v["params"] for v in stats),
                  online_hits=stats[0]["hits"],online_tokens=info["count"],
                  online_acc=stats[0]["hits"]/info["count"],online_log=log.name,
                  peer_hits=stats[1]["hits"],online_models=stats)
    return outputs[0]
