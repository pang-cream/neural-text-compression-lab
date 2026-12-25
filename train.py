"""Train ByteLSTM on the exact input bytes to be archived."""
import argparse
from datetime import timedelta
import json
from pathlib import Path
import os
from tempfile import NamedTemporaryFile
import time

import torch
from torch import distributed as dist
from torch.nn.parallel import DistributedDataParallel

from corpus import tokenize
from model import ByteLSTM, DTYPES, configure, peak_mib, synchronize
from tokenizer import PAD_ID, byte_ids


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--block", type=int, default=64)
    parser.add_argument("--hidden", type=int, default=64)
    parser.add_argument("--batch", type=int, default=128, help="blocks per GPU")
    budget = parser.add_mutually_exclusive_group()
    budget.add_argument("--steps", type=int)
    budget.add_argument("--epochs", type=int, help="passes over all corpus blocks")
    parser.add_argument("--snapshot-at", type=int, nargs="+", default=[],
                        help="save intermediate weights after these training steps")
    parser.add_argument("--snapshot-epochs", type=int, nargs="+", default=[],
                        help="save intermediate weights at the end of these epochs")
    parser.add_argument("--lr", type=float, default=0.005)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--amp", choices=DTYPES, default="fp32")
    parser.add_argument("--head", choices=("byte", "nibble"), default="byte")
    parser.add_argument("--log-every", type=int, default=100)
    parser.add_argument("--swanlab", choices=("disabled", "offline", "cloud"), default="disabled")
    parser.add_argument("--name", default=None)
    parser.add_argument("--project", default="bilstm-byte-codec")
    parser.add_argument("--workspace")
    args = parser.parse_args()
    if args.steps is None and args.epochs is None:
        args.steps = 1000
    budget_value = args.epochs if args.epochs is not None else args.steps
    if min(args.block, args.hidden, args.batch, budget_value, args.threads, args.log_every) < 1:
        parser.error("block, hidden, batch, training budget, threads and log-every must be positive")
    if args.checkpoint.resolve().is_relative_to(args.source.resolve()):
        parser.error("write the checkpoint outside the input")

    rank = int(os.environ.get("RANK", 0))
    world = int(os.environ.get("WORLD_SIZE", 1))
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    if world > 1 and args.device != "cuda":
        parser.error("distributed training requires CUDA")
    device = torch.device("cuda", local_rank) if args.device == "cuda" else torch.device("cpu")
    configure(device, args.threads, deterministic=False)
    if world > 1:
        dist.init_process_group("nccl", device_id=device, timeout=timedelta(seconds=90))
    train(args, device, rank, world)
    if world > 1:
        dist.destroy_process_group()


def save_checkpoint(path, net, spec, source_sha256, report, *, vocabulary_order=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as file:
        temporary = Path(file.name)
        try:
            payload = dict(spec=spec, state=net.state_dict(), source_sha256=source_sha256, train=report)
            if vocabulary_order is not None:
                payload["vocabulary_order"] = vocabulary_order
            torch.save(payload, file)
            file.close()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def train(args, device, rank, world):
    torch.manual_seed(args.seed)
    meta, data = tokenize(args.source)
    if not data:
        raise ValueError("Training requires a nonempty input")
    blocks = (len(data) + args.block - 1) // args.block
    if blocks < world:
        raise ValueError("Training requires at least one block per rank")
    spec = dict(block=args.block, hidden=args.hidden, blocks=blocks, head=args.head)
    tokens = torch.full((blocks * args.block,), PAD_ID, dtype=torch.int16, device=device)
    tokens[:len(data)] = byte_ids(data).to(device)
    tokens = tokens.view(blocks, args.block)
    net = ByteLSTM(**spec).to(device)
    model = DistributedDataParallel(net, device_ids=[device.index]) if world > 1 else net
    params = sum(p.numel() for p in net.parameters())
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, fused=device.type == "cuda")
    scaler = torch.amp.GradScaler(device.type, enabled=args.amp == "fp16")
    batch = min(args.batch, blocks // world)
    global_batch = batch * world
    # Use a common permutation, with equally sized shards and cycling padding at the end.
    batches_per_epoch = (blocks + global_batch - 1) // global_batch
    steps = args.epochs * batches_per_epoch if args.epochs is not None else args.steps
    snapshots = {step: f"step{step}" for step in args.snapshot_at}
    snapshots.update({epoch * batches_per_epoch: f"epoch{epoch}" for epoch in args.snapshot_epochs})
    if any(step < 1 or step >= steps for step in snapshots):
        raise ValueError("Snapshot steps and epochs must precede the final checkpoint")
    needed = batches_per_epoch * global_batch
    generator = torch.Generator(device=device).manual_seed(args.seed + 1)
    config = dict(**spec, batch_per_gpu=batch, world_size=world, steps=steps,
                  steps_per_epoch=batches_per_epoch, epochs=steps / batches_per_epoch,
                  amp=args.amp, lr=args.lr, params=params, source_bytes=len(data), seed=args.seed)
    tracking = None
    if rank == 0 and args.swanlab != "disabled":
        import swanlab
        tracking = swanlab.init(project=args.project, workspace=args.workspace,
                                experiment_name=args.name,
                                mode=args.swanlab, config=config, log_dir="work/logs/swanlab")
    synchronize(device)
    if world > 1:
        dist.barrier(device_ids=[device.index])
    start = time.perf_counter()
    for step in range(steps):
        slot = step % batches_per_epoch
        if slot == 0:
            order = torch.randperm(blocks, device=device, generator=generator)
            order = torch.cat((order, order[:needed - blocks])).view(-1, world, batch)
        ids = order[slot, rank]
        targets = tokens[ids].T.contiguous().long()
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device.type, DTYPES[args.amp], enabled=args.amp != "fp32"):
            scores = model(ids)
            loss = net.loss(scores, targets)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        if (step + 1) % args.log_every == 0 or step + 1 == steps:
            average_loss = loss.detach()
            valid = targets != PAD_ID
            correct = (net.byte_values(scores.detach()) == targets) & valid
            counts = torch.stack((correct.sum(), valid.sum()))
            if world > 1:
                dist.all_reduce(average_loss, op=dist.ReduceOp.AVG)
                dist.all_reduce(counts, op=dist.ReduceOp.SUM)
            if rank == 0:
                hits, total = counts.tolist()
                metrics = dict(step=step + 1, loss=average_loss.item(),
                               epoch=(step + 1) / batches_per_epoch,
                               byte_acc=hits / total,
                               train_MB_s=(step + 1) * global_batch * args.block /
                               (time.perf_counter() - start) / 1e6)
                print(json.dumps(metrics), flush=True)
                if tracking:
                    tracking.log({k: v for k, v in metrics.items() if k not in ("step", "epoch")},
                                 step=step + 1)
        del scores
        if rank == 0 and step + 1 in snapshots:
            number = step + 1
            path = args.checkpoint.with_stem(f"{args.checkpoint.stem}.{snapshots[number]}")
            save_checkpoint(path, net, spec, meta["sha256"],
                            dict(config, steps=number, epochs=number / batches_per_epoch))
            print(json.dumps(dict(snapshot=str(path), step=number)), flush=True)
    synchronize(device)
    elapsed = time.perf_counter() - start
    memory = peak_mib(device)
    if world > 1:
        peak = torch.tensor(memory, device=device)
        dist.all_reduce(peak, op=dist.ReduceOp.MAX)
        memory = peak.item()
    if rank == 0:
        report = dict(**config, seconds=elapsed,
                      train_MB_s=steps * global_batch * args.block / elapsed / 1e6,
                      peak_gpu_MiB=memory,
                      gpu=torch.cuda.get_device_name(device) if device.type == "cuda" else None)
        save_checkpoint(args.checkpoint, net, spec, meta["sha256"], report)
        if tracking:
            tracking.log(dict(train_final_MB_s=report["train_MB_s"], peak_gpu_MiB=memory or 0),
                         step=steps + 1)
            tracking.finish()
        print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
