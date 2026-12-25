"""Post-training storage/accuracy tradeoff for full-position residue predictors.

The fitting sample is an evenly spaced subset of the same text. Its estimated
rates are diagnostics. Use bridge_bench.py to determine the actual archive size.
"""
import argparse
import copy
import json
from pathlib import Path
import time

import numpy as np
import torch

from bridge_inference import device_for, load_model, pack_model, weight_group
from context_codec import build_model
from context_model import corpus_tokens
from dense.compact import pack_parameters
from model import peak_mib


@torch.inference_mode()
def tune(args):
    start = time.perf_counter()
    meta, _, vocab, ids = corpus_tokens(args.source)
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    spec = state["spec"]
    if (state["source_sha256"]!=meta["sha256"] or spec.get("architecture")!="residue"
            or state.get("vocabulary_order") is not None):
        raise ValueError("Use a residue model fitted to this frequency-ordered corpus")
    device = device_for(args.device)
    model = build_model(spec,dict(threads=args.threads,dtype="fp16"),device)
    model.load_state_dict(state["state"])
    candidate = copy.deepcopy(model).to(device)
    keys = sorted(set(weight_group(k,p) for k,p in model.named_parameters()))
    bits = spec["hint_bits"]
    width = spec["block"]
    n = len(ids)//width
    positions = np.linspace(0,n-1,min(n,args.blocks), dtype=int)
    truth = torch.from_numpy(ids[:n*width].reshape(n,width)[positions].astype(np.int32)).to(device)
    quotient = (truth >> bits).long().reshape(-1,1)
    low = truth & ((1<<bits)-1)
    marker = int(np.flatnonzero(vocab==30)[0]) if np.any(vocab==30) else -1
    body = truth!=marker
    body_count = int(body.sum())
    cache = {}
    count = sum(p.numel() for p in model.parameters())
    temperature_grid = [.6,.7,.8,.9,1.,1.1,1.2,1.35,1.5,1.75,2.]

    def evaluate(plan):
        tag = tuple(plan[k] for k in keys)
        if tag in cache:
            return cache[tag]
        weights = pack_model(model,"mixed",plan,"symbols")
        payload = pack_parameters(weights,count)
        load_model(candidate,weights,"mixed",plan,"symbols")
        if candidate.recurrent is not None:
            candidate.recurrent.flatten_parameters()
        pieces = []
        for i in range(0,len(positions),args.batch):
            hints = low[i:i+args.batch].T
            empty = torch.empty((hints.shape[1],0),dtype=torch.int32,device=device)
            output = candidate(empty,hints=hints).transpose(0,1).contiguous().float()
            output[..., -1].masked_fill_(hints.T + ((output.size(-1)-1)<<bits)>=len(vocab),-torch.inf)
            pieces.append(output)
        logits = torch.cat(pieces).view(truth.numel(),-1)
        good = (logits.argmax(1)==quotient[:,0]).view_as(body)
        hits = int(good.sum())
        body_hits = int((body&good).sum())
        # Use the precise 15-bit CDF floor and the first quotient's surplus.
        costs = []
        for temperature in temperature_grid:
            prob = torch.softmax(logits/temperature,dim=-1)
            freq = (prob*(32768-logits.size(1))).int()+1
            freq[:,0] += (32768-freq.sum(1,dtype=torch.int32))
            selected = freq.gather(1,quotient)
            costs.append((15.-selected.float().log2()).double().mean())
        rates = torch.stack(costs).tolist()
        best = int(np.argmin(rates))
        estimated = round(rates[best]*len(ids)/8)
        row = dict(bits=plan,weight_bytes=len(payload),temp=temperature_grid[best],
                   estimated_correction_B=estimated,estimate_B=estimated+len(payload),
                   accuracy=hits/truth.numel(),body_accuracy=body_hits/max(1,body_count))
        print(json.dumps(row), flush=True)
        cache[tag] = row
        return row

    baselines = [evaluate(dict.fromkeys(keys,b)) for b in (4,5,6,7,8)]
    def score(row):
        gap=max(0.,args.target-row["accuracy"])+max(0.,args.target_body-row["body_accuracy"])
        return (gap,row["estimate_B"])

    current = min(baselines,key=score)
    history = [current]
    for round_id in range(args.rounds):
        old = current
        for key in (keys if round_id%2==0 else reversed(keys)):
            options=[evaluate({**current["bits"],key:b}) for b in (4,5,6,7,8)]
            current=min(options+[current],key=score)
        history.append(current)
        if current==old:
            break
    result=dict(**current,target=args.target,target_body=args.target_body,
                checkpoint=args.checkpoint.name,source_sha256=meta["sha256"],
                params=count,sample_tokens=truth.numel(),tested=len(cache),
                path=history,baselines=baselines,seconds=time.perf_counter()-start,
                peak_gpu_MiB=peak_mib(device))
    args.output.parent.mkdir(exist_ok=True,parents=True)
    with args.output.open("x") as file:
        file.write(json.dumps(result,indent=2)+"\n")
    print(json.dumps({k:v for k,v in result.items() if k not in ("baselines","path")}),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("source",type=Path)
    p.add_argument("checkpoint",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("--target",type=float,default=.99)
    p.add_argument("--target-body",type=float,default=.99)
    p.add_argument("--blocks",type=int,default=16384)
    p.add_argument("--batch",type=int,default=2048)
    p.add_argument("--rounds",type=int,default=3)
    p.add_argument("--device",choices=("cpu","cuda"),default="cuda")
    p.add_argument("--threads",type=int,default=4)
    args=p.parse_args()
    if (min(args.blocks,args.rounds,args.batch,args.threads)<1 or
            min(args.target,args.target_body)<0 or max(args.target,args.target_body)>1):
        p.error("Use positive sizes and targets within [0,1]")
    tune(args)


if __name__=="__main__":
    main()
