"""Causal model for entropy coding a stream of low-bit character IDs."""
import argparse
import json
from math import log
from pathlib import Path
import time

import torch
from torch import nn
import torch.nn.functional as F

from context_model import corpus_tokens
from model import configure, DTYPES, peak_mib, synchronize
from train import save_checkpoint


class StreamGRU(nn.Module):
    def __init__(self, bits, block, hidden, width, layers):
        super().__init__()
        self.classes = 1 << bits
        self.block = block
        self.embedding = nn.Embedding(self.classes + 1, width)
        self.gru = nn.GRU(width, hidden, layers)
        self.output = nn.Linear(hidden, self.classes)

    def forward(self, symbols, state=None):
        values, state = self.gru(self.embedding(symbols), state)
        return self.output(values), state


def train(args):
    device = torch.device("cuda:0" if args.device == "cuda" else "cpu")
    configure(device, args.threads, False)
    torch.manual_seed(args.seed)
    meta, _, vocab, ids = corpus_tokens(args.source)
    book = None
    if args.codebook:
        from tokenizer import reorder_tokens
        book = json.loads(args.codebook.read_text())
        if args.anchors or book["source_sha256"] != meta["sha256"] or book["bits"] != args.bits:
            raise ValueError("Use the same vocabulary and low-bit width for both stages")
        vocab, ids = reorder_tokens(vocab, ids, book["order"])
        if vocab.tolist() != book["codepoints"]:
            raise ValueError("Inconsistent vocabulary permutation")
    if (1 << args.bits) >= len(vocab):
        raise ValueError("Use a stream with at least two possible high parts")
    if args.anchors:
        ids = ids[::2].copy()
    spec = {key: getattr(args, key) for key in ("bits", "block", "hidden", "width", "layers")}
    net = StreamGRU(**spec).to(device)
    previous = None
    if args.initialize_from:
        ck = torch.load(args.initialize_from, weights_only=True, map_location="cpu")
        old_spec = dict(ck["spec"], block=args.block)
        previous = ck["train"]
        if (old_spec != spec or ck["source_sha256"] != meta["sha256"]
                or (previous.get("stages") == "even anchors") != args.anchors
                or previous.get("permutation_sha256") != (book or {}).get("permutation_sha256")):
            raise ValueError("The stream checkpoint must use the same model, data and vocabulary")
        net.load_state_dict(ck["state"])
        del ck
    count = len(ids)
    blocks = (count + args.block - 1) // args.block
    batch = min(args.batch, blocks)
    source = torch.full((blocks * args.block,), -100, dtype=torch.int32, device=device)
    source[:count] = torch.from_numpy((ids & (net.classes - 1)).astype("int32")).to(device)
    source = source.view(blocks, args.block)
    optimizer = torch.optim.AdamW(net.parameters(), lr=args.lr, fused=device.type == "cuda")
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs, eta_min=0.05 * args.lr)
    scaler = torch.amp.GradScaler(device.type, enabled=args.amp == "fp16")
    report = dict(**spec, architecture="causal-gru", params=sum(p.numel() for p in net.parameters()),
                  stages="even anchors" if args.anchors else "low bits only",
                  amp=args.amp, seed=args.seed, epochs=args.epochs,
                  tokens=count, batch_per_gpu=batch, source_bytes=meta["bytes"], lr=args.lr)
    if book:
        report["permutation_sha256"] = book["permutation_sha256"]
        report["codebook"] = args.codebook.name
    if previous:
        report.update(initial_checkpoint=args.initialize_from.name,
                      initial_epochs=previous.get("initial_epochs", 0) + previous["completed_epochs"],
                      initial_seconds=previous.get("initial_seconds", 0) + previous["seconds"],
                      initial_peak_gpu_MiB=previous["peak_gpu_MiB"])
    tracking = None
    if args.swanlab != "disabled":
        import swanlab
        tracking = swanlab.init(project=args.project, workspace=args.workspace, experiment_name=args.name,
                                log_dir="work/logs/swanlab", mode=args.swanlab, config=report)
    print(json.dumps(report), flush=True)
    synchronize(device)
    start = time.perf_counter()
    for epoch in range(1, args.epochs + 1):
        totals = torch.zeros(2, dtype=torch.float64, device=device)
        order = torch.randperm(blocks, device=device)
        for index in order.split(batch):
            target = source[index].long().T.contiguous()
            inputs = F.pad(target[:-1], (0, 0, 1, 0), value=net.classes).clamp_min_(0)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device.type, DTYPES[args.amp], enabled=args.amp != "fp32"):
                logits, _ = net(inputs)
                loss = F.cross_entropy(logits.flatten(0, 1), target.flatten())
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(net.parameters(), max_norm=1)
            scaler.step(optimizer)
            scaler.update()
            with torch.no_grad():
                valid = (target != -100).sum()
                totals[0] += loss.detach().double() * valid
                totals[1] += (logits.argmax(-1) == target).sum()
        scheduler.step()
        nats, correct = totals.tolist()
        seconds = time.perf_counter() - start
        metrics = dict(loss=nats / count, low_code_acc=correct / count,
                       train_bits_per_code=nats / (count * log(2)),
                       train_source_MB_s=meta["bytes"] * epoch / seconds / 1e6)
        print(json.dumps(dict(epoch=epoch, **metrics)), flush=True)
        if tracking:
            tracking.log(metrics, step=epoch)
        if epoch in args.snapshot_epochs or epoch == args.epochs:
            path = args.checkpoint if epoch == args.epochs else args.checkpoint.with_stem(
                f"{args.checkpoint.stem}.epoch{epoch}")
            save_checkpoint(path, net, spec, meta["sha256"],
                            dict(report, completed_epochs=epoch, seconds=seconds,
                                 peak_gpu_MiB=peak_mib(device)))
    if tracking:
        tracking.finish()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--bits", type=int, default=11, choices=(8, 9, 10, 11))
    parser.add_argument("--anchors", action="store_true", help="model even positions in the full vocabulary")
    parser.add_argument("--codebook", type=Path, help="use the character predictor's permuted ID order")
    parser.add_argument("--initialize-from", type=Path, help="continue a previous stream predictor")
    parser.add_argument("--block", type=int, default=256)
    parser.add_argument("--batch", type=int, default=128)
    parser.add_argument("--hidden", type=int, default=256)
    parser.add_argument("--width", type=int, default=128)
    parser.add_argument("--layers", type=int, default=2)
    parser.add_argument("--lr", type=float, default=0.0028)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--snapshot-epochs", type=int, nargs="+", default=[])
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--amp", choices=DTYPES, default="fp16")
    parser.add_argument("--swanlab", choices=("disabled", "offline", "cloud"), default="disabled")
    parser.add_argument("--workspace", default="pang_cream")
    parser.add_argument("--project", default="Interesting")
    parser.add_argument("--name")
    args = parser.parse_args()
    if min(args.threads, args.block, args.batch, args.hidden, args.width, args.epochs, args.layers) < 1:
        parser.error("Provide positive dimensions, threads and epochs")
    if args.block > 8192 or args.lr <= 0 or any(not 0 < e < args.epochs for e in args.snapshot_epochs):
        parser.error("Choose block <= 8192, positive lr and snapshots before the final epoch")
    paths = [args.checkpoint] + [args.checkpoint.with_stem(f"{args.checkpoint.stem}.epoch{epoch}")
                                 for epoch in args.snapshot_epochs]
    if any(path.resolve().is_relative_to(args.source.resolve()) for path in paths):
        parser.error("Choose a checkpoint path outside the source")
    if any(p and p.resolve() == path.resolve() for p in (args.codebook, args.initialize_from) for path in paths):
        parser.error("Keep the codebook and the original checkpoint distinct from the new weights")
    train(args)


if __name__ == "__main__":
    main()
