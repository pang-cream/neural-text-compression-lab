"""Fit a per-position memory as a same-corpus reconstruction upper-bound experiment."""
import argparse
from datetime import timedelta
import json
from math import isqrt
import os
from pathlib import Path
import time

import torch
from torch import distributed as dist

from context_model import ContextLSTM, block_count, corpus_tokens, indices
from model import configure, peak_mib
from train import save_checkpoint


def fit(args, rank, world, device):
    manifest, _, alphabet, ids = corpus_tokens(args.source)
    prior = torch.load(args.prior, map_location="cpu", weights_only=True)
    if prior["source_sha256"] != manifest["sha256"] or prior["spec"]["symbols"] != alphabet.size:
        raise ValueError("The shared checkpoint must match the training corpus")
    if prior["spec"].get("memory_groups") or prior["spec"].get("slot_memory"):
        raise ValueError("Use a shared contextual checkpoint for the frozen LSTM")
    spec = dict(prior["spec"], address_blocks=block_count(ids.size, prior["spec"]["block"]),
                slot_memory=True)
    block = spec["block"]
    symbols = spec["symbols"]
    _, hole_positions = indices(block, spec["stride"])
    per_rank = (spec["address_blocks"] + world - 1) // world
    start = rank * per_rank * block
    selected = ids[start:start + per_rank * block]
    shard = torch.full((per_rank * block,), -1, dtype=torch.int32, device=device)
    shard[:selected.size] = torch.from_numpy(selected.astype("int32")).to(device)
    labels = shard.view(per_rank, block).index_select(1, torch.from_numpy(hole_positions).to(device))
    model = ContextLSTM(**spec) if rank == 0 else None
    # Same digit partition as the contextual output head.
    base = isqrt(symbols - 1) + 1
    scale = max(1, base - 1)
    target = torch.stack((labels // base, labels % base), dim=-1).float() / scale
    valid = labels >= 0
    target.masked_fill_(~valid[..., None], 0.5)
    weights = torch.full_like(target, 0.5)
    config = dict(**spec, epochs=args.epochs, params=sum(p.numel() for p in model.parameters())
                  if model is not None else 0, slot_parameters=spec["address_blocks"] * len(hole_positions) * 2,
                  batch_per_gpu=args.batch, world_size=world, lr=args.lr, prior=args.prior.name,
                  source_bytes=manifest["bytes"], frozen_context=True)
    tracking = None
    if rank == 0 and args.swanlab:
        import swanlab
        tracking = swanlab.init(project=args.project, workspace=args.workspace, experiment_name=args.name,
                                mode="cloud", log_dir="work/logs/swanlab", config=config)
    if world > 1:
        dist.barrier(device_ids=[device.index])
    began = time.perf_counter()
    for epoch in range(1, args.epochs + 1):
        # This is one SGD step on 1/2 ||memory - target||^2 for each selected row.
        # Rows are independent, so no gradient exchange is needed across their owners.
        for guess, expected in zip(weights.split(args.batch), target.split(args.batch), strict=True):
            guess.lerp_(expected, args.lr)
        rounded = torch.round(weights * scale).to(torch.int32)
        decoded = rounded[..., 0] * base + rounded[..., 1]
        count = valid.sum()
        totals = torch.stack(((weights - target).double().square().sum() / 2,
                              ((decoded == labels) & valid).sum(), count))
        if world > 1:
            dist.all_reduce(totals, op=dist.ReduceOp.SUM)
        if rank == 0:
            loss, correct, total = totals.tolist()
            metrics = dict(slot_loss=loss / total, rounded_slot_acc=correct / total)
            print(json.dumps(dict(epoch=epoch, **metrics)), flush=True)
            if tracking:
                tracking.log(metrics, step=epoch)
    memory = weights
    if world > 1:
        memory = torch.empty((per_rank * world, *weights.shape[1:]), dtype=weights.dtype, device=device)
        dist.all_gather_into_tensor(memory, weights)
    if rank == 0:
        missing, extra = model.load_state_dict(prior["state"], strict=False)
        if missing != ["slot_memory.weight"] or extra:
            raise ValueError(f"Frozen checkpoint layout differs: {missing}, {extra}")
        with torch.no_grad():
            model.slot_memory.weight.copy_(memory[:spec["address_blocks"]].flatten(1).cpu())
        report = dict(config, completed_epochs=args.epochs, seconds=time.perf_counter() - began,
                      peak_gpu_MiB=peak_mib(device))
        save_checkpoint(args.checkpoint, model, spec, manifest["sha256"], report)
        print(json.dumps(report), flush=True)
        if tracking:
            tracking.finish()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("prior", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch", type=int, default=1024)
    parser.add_argument("--lr", type=float, default=0.5)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--swanlab", action="store_true")
    parser.add_argument("--project", default="bilstm-byte-codec")
    parser.add_argument("--workspace")
    parser.add_argument("--name", default="context-slot-memory-ceiling")
    args = parser.parse_args()
    if min(args.epochs, args.batch, args.threads) < 1 or not 0 < args.lr <= 1:
        parser.error("positive settings and a learning rate in (0, 1] are required")
    if args.checkpoint.resolve().is_relative_to(args.source.resolve()):
        parser.error("write the checkpoint outside the corpus")
    world, rank = int(os.environ.get("WORLD_SIZE", 1)), int(os.environ.get("RANK", 0))
    device = torch.device("cuda", int(os.environ.get("LOCAL_RANK", 0))) if args.device == "cuda" else torch.device("cpu")
    if world > 1 and device.type != "cuda":
        parser.error("distributed fitting requires CUDA")
    configure(device, args.threads, deterministic=False)
    if world > 1:
        dist.init_process_group("nccl", device_id=device, timeout=timedelta(seconds=120))
    fit(args, rank, world, device)
    if world > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
