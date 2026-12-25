"""CPU coding under three to eight alternative vocabulary permutations.

All permutations have the same rank cut-off. The complete compressed map
bundle and per-group priors are carried in the archive. No temporary files
containing ID lists or model paths are required at decode time.
"""
from contextlib import ExitStack
import json
import struct
import subprocess
import time

import numpy as np

from dense.compact import unpack_values
from dense.stack import LOG, environment, program, branch_quality


def bundle(maps):
    if not 2<=len(maps)<=7:
        raise ValueError("Expected two to seven secondary vocabularies")
    return b"".join(struct.pack("<H",len(blob))+blob for blob in maps)


def unpack(data,count):
    if not 2<=count<=7:
        raise ValueError("Unsupported number of permutations")
    result=[]
    pos=0
    for _ in range(count):
        if pos+2>len(data):
            raise ValueError("Missing permutation header")
        n,=struct.unpack_from("<H",data,pos)
        pos+=2
        if n<2 or pos+n>len(data):
            raise ValueError("Truncated permutation")
        result.append(data[pos:pos+n])
        pos+=n
    if pos!=len(data):
        raise ValueError("Trailing permutation data")
    return result


def setup(folder, spec, info, parts, threads, codes=None, costs=False):
    if spec["payload_codec"]!="context" or not 9<=info["depth"]<=13:
        raise ValueError("The ensemble needs direct CPU symbols")
    width=1<<info["depth"]
    direct=min(spec.get("bases",spec["symbols"]),width-64)
    types=np.fromfile(folder/"types.bin",dtype="u1")
    if len(types)!=width:
        raise ValueError("Incomplete vocabulary types")
    extra=info["stack"]["extra_policies"]
    maps=[None,*unpack(parts["tree_map"],1+len(extra))]
    if codes is not None:
        tail=np.flatnonzero(codes>=width-64)+1
    for i,blob in enumerate(maps):
        target=folder/str(i)
        target.mkdir()
        mapping=np.arange(width,dtype="<u2")
        if blob:
            mapping[:direct]=unpack_values(blob,direct)
            if not np.array_equal(np.sort(mapping[:direct]),np.arange(direct)):
                raise ValueError("Invalid vocabulary permutation")
        mapping.tofile(target/"mapping")
        alternate=np.empty_like(types)
        alternate[mapping]=types
        alternate.tofile(target/"first.types")
        if codes is not None:
            stream=mapping[codes]
            stream[tail]=codes[tail]
            stream.tofile(target/"input.ids")
    env=environment(info,0,costs)
    env.update(BRG_TREES=str(len(maps)),BRG_WORKERS=str(max(1,threads)))
    return env


def encode(args,spec,parts,info,folder,codes,report):
    info["stack"]["extra_policies"]=list(args.extra_policy)
    env=setup(folder,spec,info,parts,args.threads,codes,args.bit_budget)
    k=int(env["BRG_TREES"])
    stamp=time.time_ns()
    logs=[LOG/f"ensemble-c-{stamp}-{i}.log" for i in range(k)]
    elapsed=[None]*k
    jobs={}
    with ExitStack() as stack:
        try:
            for i in range(k):
                output=stack.enter_context(logs[i].open("wb"))
                start=time.perf_counter()
                jobs[i]=(subprocess.Popen([str(program(info)),"measure","0","input.ids"],
                         cwd=folder/str(i),env=env,stdout=output,stderr=output),start)
            while jobs:
                for index,(worker,start) in list(jobs.items()):
                    if worker.poll() is None:
                        continue
                    if worker.returncode:
                        raise RuntimeError(f"Failed to fit tree {index}. Check {logs[index]}")
                    elapsed[index]=time.perf_counter()-start
                    del jobs[index]
                if jobs:
                    time.sleep(.1)
        finally:
            for worker,_ in jobs.values():
                if worker.poll() is None:
                    worker.terminate()
                worker.wait()
    log=LOG/f"ensemble-c-{stamp}.log"
    with log.open("wb") as f:
        stats=subprocess.check_output([str(program(info)),"pack-many"],cwd=folder,env=env,stderr=f)
    report.update(tree_elapsed_seconds=elapsed,tree_active_seconds=elapsed,tree_logs=[p.name for p in logs],
                  tree_work_bytes=sum((folder/str(i)/"first.path").stat().st_size for i in range(k)),
                  tree_costs=json.loads(stats),replay_log=log.name)
    branch_quality(logs,info,report,True)
    return (folder/"payload").read_bytes()


def decode(args,spec,parts,info,folder,report):
    env=setup(folder,spec,info,parts,args.threads)
    log=LOG/f"ensemble-d-{time.time_ns()}.log"
    (folder/"payload").write_bytes(parts["tokens"])
    with log.open("wb") as out:
        subprocess.run([str(program(info)),"decode-many"],cwd=folder,env=env,stdout=out,stderr=out,check=True)
    report.update(context_log=log.name,parallel_workers=min(args.threads,int(env["BRG_TREES"])-1))
    branch_quality([log],info,report)
    return (folder/"decoded.ids").read_bytes(),None
