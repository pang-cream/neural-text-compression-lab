"""Fit masked-character predictors on archived anchors or low-bit streams."""
import argparse
from contextlib import contextmanager
from datetime import timedelta
import json
import os
from pathlib import Path
import time

import torch
from torch import distributed as dist
from torch.nn.parallel import DistributedDataParallel

from context_model import block_count, column_count, corpus_tokens, indices, make_model
from model import DTYPES, configure, peak_mib, synchronize
from train import save_checkpoint


@contextmanager
def quantized_pass(network, bits):
    """Use rounded weights for forward/backward, then update FP32 master weights."""
    if not bits:
        yield
        return
    limit = (1 << (bits - 1)) - 1
    saved = []
    try:
        with torch.no_grad():
            for param in network.parameters():
                saved.append((param, param.clone()))
                rows = param.shape[0] if param.ndim > 1 else 1
                # Match deployment, including conversion to FP16 before quantization.
                matrix = param.half().float().view(rows, -1)
                scale = matrix.abs().amax(1, keepdim=True) / limit
                scale.masked_fill_(scale == 0, 1)
                values = (matrix / scale).round_().clamp_(-limit, limit)
                param.copy_((values * scale).half().view_as(param))
        yield
    finally:
        with torch.no_grad():
            for param, original in saved:
                param.copy_(original)


def training_chunks(models, bounds, batch, world, rank, generator, device):
    global_batch = world * batch
    for model, (first, end) in zip(models, bounds, strict=True):
        length = end - first
        order = torch.randperm(length, device=device, generator=generator)
        extra = -length % global_batch
        if extra:
            order = torch.cat((order, order[:extra]))
        for chunk in order.view(-1, world, batch):
            yield model, chunk[rank] + first if first else chunk[rank]


def train(args, device, rank, world):
    torch.manual_seed(args.seed)
    meta, _, alphabet, ids = corpus_tokens(args.source)
    order = None
    if args.codebook:
        from tokenizer import reorder_tokens

        book = json.loads(args.codebook.read_text())
        if book["source_sha256"] != meta["sha256"] or book["bits"] != args.hint_bits:
            raise ValueError("The codebook needs the same corpus and hint width")
        order = book["order"]
        alphabet, ids = reorder_tokens(alphabet, ids, order)
        if alphabet.tolist() != book["codepoints"]:
            raise ValueError("Codebook and vocabulary disagree")
    size, symbols = ids.size, alphabet.size
    blocks = block_count(size, args.block)
    batch = min(args.batch, blocks // (world * args.experts))
    if not batch or not column_count(size, args.block, indices(args.block, args.stride)[1]):
        raise ValueError("The corpus needs masked tokens and at least one block per rank")
    spec = dict(symbols=int(symbols), block=args.block, stride=args.stride,
                hidden=args.hidden, width=args.width, layers=args.layers, direction=args.direction)
    if args.architecture != "lstm":
        spec["architecture"] = args.architecture
    if args.architecture == "transformer":
        spec.update(heads=args.heads, ff_width=args.ff_width)
    if args.architecture in ("bridge", "residue"):
        spec.update(hint_bits=args.hint_bits, direct=args.direct)
        if args.single_code:
            spec["single_code"] = True
        if args.cell != "gru":
            spec["cell"] = args.cell
        if args.hash_rows:
            spec.update(hash_rows=args.hash_rows, hash_width=args.hash_width)
        if args.block_signal:
            spec["block_signal"] = args.block_signal
        if args.position_signal:
            spec["position_signal"] = args.position_signal
        if args.experts > 1:
            spec.update(experts=args.experts, embedding_rows=args.embedding_rows)
    if args.conditional_candidates:
        spec["conditional_candidates"] = args.conditional_candidates
    if args.memory_groups:
        spec.update(address_blocks=blocks, memory_groups=args.memory_groups, memory_width=args.memory_width)
    tokens = torch.full((blocks * args.block,), symbols, dtype=torch.int32, device=device)
    tokens[:size] = torch.from_numpy(ids.astype("int32")).to(device)
    tokens = tokens.view(blocks, args.block)
    net = make_model(spec).to(device)
    previous = None
    if args.initialize_from:
        checkpoint = torch.load(args.initialize_from, map_location="cpu", weights_only=True)
        original_spec = dict(checkpoint["spec"])
        if args.block_signal:
            original_spec["block_signal"] = args.block_signal
        if args.position_signal:
            original_spec["position_signal"] = args.position_signal
        if (original_spec != spec or checkpoint["source_sha256"] != meta["sha256"]
                or checkpoint.get("vocabulary_order") != order):
            raise ValueError("Initial weights must have the same architecture, corpus and vocabulary")
        net.load_state_dict(checkpoint["state"])
        previous = checkpoint["train"]
        del checkpoint
    if args.experts > 1:
        from bridge_model import expert_ranges

        models = list(net)
        bounds = expert_ranges(blocks, args.experts)
    else:
        models = [DistributedDataParallel(net, device_ids=[device.index]) if world > 1 else net]
        bounds = [(0, blocks)]
    prediction = net[0] if args.experts > 1 else net
    parameters = [network.parameters() for network in models]
    if args.memory_groups:
        memory = net.block_memory.weight
        parameters = [[{"params": [p for p in net.parameters() if p is not memory]},
                       {"params": [memory], "lr": args.memory_lr}]]
    if args.hash_rows:
        memory = net.neighborhoods.entries.weight
        parameters = [[{"params": [p for p in net.parameters() if p is not memory]},
                       {"params": [memory], "lr": args.memory_lr}]]
    # Each update acts on a single expert. Avoid scanning inactive parameter lists.
    optimizers = {network: torch.optim.AdamW(params, lr=args.lr, fused=device.type == "cuda")
                  for network, params in zip(models, parameters, strict=True)}
    scaler = torch.amp.GradScaler(device.type, enabled=args.amp == "fp16")
    config = dict(**spec, epochs=args.epochs, blocks=blocks, tokens=int(size),
                  batch_per_gpu=batch, world_size=world, amp=args.amp, lr=args.lr, seed=args.seed,
                  params=sum(p.numel() for p in net.parameters()), source_bytes=meta["bytes"])
    global_batch = world * batch
    steps_per_epoch = sum((end - first + global_batch - 1) // global_batch for first, end in bounds)
    config["steps_per_epoch"] = steps_per_epoch
    if previous:
        config.update(initial_checkpoint=args.initialize_from.name,
                      initial_epochs=previous["completed_epochs"] + previous.get("initial_epochs", 0),
                      initial_seconds=previous["seconds"] + previous.get("initial_seconds", 0),
                      initial_peak_gpu_MiB=previous["peak_gpu_MiB"])
    if args.qat_bits:
        config["qat_bits"] = args.qat_bits
    if args.codebook:
        config["codebook"] = args.codebook.name
        config["permutation_sha256"] = book["permutation_sha256"]
    schedulers = []
    if args.cosine:
        schedulers = [torch.optim.lr_scheduler.CosineAnnealingLR(
            opt, T_max=args.epochs, eta_min=args.lr * 0.05) for opt in optimizers.values()]
        config["schedule"] = "cosine"
    if args.memory_groups or args.hash_rows:
        config["memory_lr"] = args.memory_lr
    generator = torch.Generator(device=device).manual_seed(args.seed + 1)
    tracking = None
    if rank == 0 and args.swanlab != "disabled":
        import swanlab

        tracking = swanlab.init(project=args.project, workspace=args.workspace, experiment_name=args.name,
                                log_dir="work/logs/swanlab", mode=args.swanlab, config=config)
    if world > 1:
        dist.barrier(device_ids=[device.index])
    synchronize(device)
    started = time.perf_counter()
    for epoch in range(1, args.epochs + 1):
        epoch_totals = torch.zeros(3, dtype=torch.float64, device=device)
        for model, batch_ids in training_chunks(models, bounds, batch, world, rank, generator, device):
            optimizer = optimizers[model]
            block = tokens[batch_ids].long()
            anchors = block.index_select(1, prediction.anchor_pos)
            targets = block.index_select(1, prediction.hole_pos).T.contiguous()
            hints = targets & ((1 << args.hint_bits) - 1) if args.hint_bits else None
            optimizer.zero_grad(set_to_none=True)
            with quantized_pass(model, args.qat_bits):
                with torch.autocast(device.type, DTYPES[args.amp], enabled=args.amp != "fp32"):
                    scores = model(anchors, batch_ids, hints) if args.hint_bits else model(anchors, batch_ids)
                    loss = prediction.loss(scores, targets)
                scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            with torch.no_grad():
                valid = targets != symbols
                guessed = (prediction.predict_scores(scores, hints=hints) if args.hint_bits
                           else prediction.predict_scores(scores))
                exact = ((guessed == targets) & valid).sum()
                count = valid.sum()
                epoch_totals += torch.stack((loss.detach().double() * count, exact, count))
        if world > 1:
            dist.all_reduce(epoch_totals, op=dist.ReduceOp.SUM)
        for scheduler in schedulers:
            scheduler.step()
        if rank == 0:
            loss_total, correct, count = epoch_totals.tolist()
            seconds = time.perf_counter() - started
            metrics = dict(epoch=epoch, loss=loss_total / count, masked_char_acc=correct / count,
                           train_source_MB_s=meta["bytes"] * epoch / seconds / 1e6)
            print(json.dumps(metrics), flush=True)
            if tracking:
                tracking.log({k: v for k, v in metrics.items() if k != "epoch"}, step=epoch)
            if epoch in args.snapshot_epochs or epoch == args.epochs:
                checkpoint = args.checkpoint if epoch == args.epochs else args.checkpoint.with_stem(
                    f"{args.checkpoint.stem}.epoch{epoch}")
                save_checkpoint(checkpoint, net, spec, meta["sha256"],
                                dict(config, completed_epochs=epoch, seconds=seconds,
                                     peak_gpu_MiB=peak_mib(device)), vocabulary_order=order)
                print(json.dumps(dict(checkpoint=str(checkpoint), epoch=epoch)), flush=True)
    if tracking:
        tracking.finish()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--batch", type=int, default=128, help="blocks per GPU")
    parser.add_argument("--block", type=int, default=64)
    parser.add_argument("--stride", type=int, default=2, help="retain one anchor every N character slots")
    parser.add_argument("--hidden", type=int, default=64)
    parser.add_argument("--width", type=int, default=32)
    parser.add_argument("--layers", type=int, default=1)
    parser.add_argument("--architecture", choices=("lstm", "mlp", "conv", "transformer", "bridge", "residue"),
                        default="lstm")
    parser.add_argument("--hint-bits", type=int, default=0, help="archived low bits per gap for bridge")
    parser.add_argument("--codebook", type=Path, help="context-aware vocabulary from context_codebook.py")
    parser.add_argument("--initialize-from", type=Path, help="start a new optimizer from fitted weights")
    parser.add_argument("--qat-bits", type=int, default=0, choices=(0, 4, 5, 6, 8),
                        help="train with per-row weight rounding for a bridge or residue checkpoint")
    parser.add_argument("--single-code", action="store_true",
                        help="one input position per token in the residue model")
    parser.add_argument("--cell", choices=("gru", "lstm", "conv"), default="gru",
                        help="recurrent cell or gated temporal convolution in bridge and residue models")
    parser.add_argument("--direct", type=int, default=2048, help="minimum number of direct character logits")
    parser.add_argument("--cosine", action="store_true", help="anneal the learning rate to 5%%")
    parser.add_argument("--experts", type=int, default=1, help="one bridge network per range of blocks")
    parser.add_argument("--embedding-rows", type=int, default=0,
                        help="hash rare anchor IDs into this many rows per expert")
    parser.add_argument("--hash-rows", type=int, default=0, help="rows per shared neighborhood bank")
    parser.add_argument("--hash-width", type=int, default=48, help="features per neighborhood bank")
    parser.add_argument("--block-signal", type=float, default=0.0,
                        help="amplitude of deterministic signed features from the global block number")
    parser.add_argument("--position-signal", type=float, default=0.0,
                        help="amplitude of deterministic signed features from the global gap number")
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--ff-width", type=int, default=224)
    parser.add_argument("--conditional-candidates", type=int, default=0,
                        help="score this many coarse IDs with the conditional character head")
    parser.add_argument("--direction", choices=("bidirectional", "forward"), default="bidirectional")
    parser.add_argument("--memory-groups", type=int, default=0, help="learned local vectors per block")
    parser.add_argument("--memory-width", type=int, default=8)
    parser.add_argument("--memory-lr", type=float, default=0.015)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--lr", type=float, default=0.003)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--snapshot-epochs", type=int, nargs="+", default=[])
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--amp", choices=DTYPES, default="fp16")
    parser.add_argument("--swanlab", choices=("disabled", "offline", "cloud"), default="disabled")
    parser.add_argument("--workspace")
    parser.add_argument("--project", default="bilstm-byte-codec")
    parser.add_argument("--name")
    args = parser.parse_args()
    if min(args.epochs, args.batch, args.hidden, args.width, args.layers, args.threads) < 1 or min(args.block, args.stride) < 2:
        parser.error("positive training settings and a block and stride of at least two are required")
    if any(not 1 <= e < args.epochs for e in args.snapshot_epochs):
        parser.error("snapshot epochs must precede the final epoch")
    if args.architecture == "transformer" and (min(args.heads, args.ff_width) < 1 or args.hidden % args.heads):
        parser.error("Transformer heads must divide the hidden width and feed-forward width must be positive")
    if args.architecture != "lstm" and args.direction != "bidirectional":
        parser.error("--direction forward is available for the LSTM")
    if not 0 <= args.hint_bits <= 16 or args.direct < 1:
        parser.error("invalid hint width or direct character count")
    if args.hint_bits and args.architecture not in ("bridge", "residue"):
        parser.error("--hint-bits requires the bridge or residue architecture")
    if args.codebook and (not args.hint_bits or args.codebook.resolve() == args.checkpoint.resolve()):
        parser.error("Use a hinted predictor and a separate codebook path")
    if args.qat_bits and args.architecture not in ("bridge", "residue"):
        parser.error("Row-wise quantization is available for bridge and residue models")
    outputs = [args.checkpoint] + [args.checkpoint.with_stem(f"{args.checkpoint.stem}.epoch{epoch}")
                                  for epoch in args.snapshot_epochs]
    if any(src and src.resolve() == dest.resolve()
           for src in (args.initialize_from, args.codebook) for dest in outputs):
        parser.error("Choose output paths distinct from initial weights and codebook")
    if args.architecture == "residue" and not args.hint_bits:
        parser.error("residue requires --hint-bits")
    if args.single_code and args.architecture != "residue":
        parser.error("--single-code is specific to residue models")
    if args.cell != "gru" and args.architecture not in ("bridge", "residue"):
        parser.error("--cell is specific to bridge and residue models")
    if args.cell == "conv" and not args.single_code:
        parser.error("Use --architecture residue --single-code with --cell conv")
    if args.architecture in ("bridge", "residue") and (args.memory_groups or args.conditional_candidates):
        parser.error("the bridge model uses its own character head and memory")
    if args.experts < 1 or args.embedding_rows < 0 or (args.embedding_rows and args.experts == 1):
        parser.error("use positive experts and a nonnegative expert embedding row count")
    if args.experts > 1 and args.architecture != "bridge":
        parser.error("--experts requires the bridge architecture")
    if args.block_signal and (args.architecture != "bridge" or args.hint_bits or args.width < 32
                              or not 0 < args.block_signal <= 2.0):
        parser.error("Use an unhinted bridge, width >=32 and a block signal in (0, 2]")
    if args.position_signal and (args.architecture != "bridge" or args.hint_bits or args.width < 32
                                 or not 0 < args.position_signal <= 2.0 or args.block_signal):
        parser.error("Use an unhinted bridge, width >=32 and only a position signal in (0, 2]")
    if args.hash_rows and (args.architecture != "bridge" or args.experts != 1 or args.hint_bits
                           or args.hash_width < 1 or args.hash_rows < 2 or args.hash_rows & (args.hash_rows-1)):
        parser.error("Hash banks need one unhinted bridge with power-of-two rows and positive width")
    if args.conditional_candidates < 0:
        parser.error("conditional candidates must be nonnegative")
    if not 0 <= args.memory_groups <= args.block or args.memory_width < 1 or args.memory_lr <= 0:
        parser.error("invalid learned block embedding settings")
    if args.checkpoint.resolve().is_relative_to(args.source.resolve()):
        parser.error("write the checkpoint outside the corpus")
    rank, world = int(os.environ.get("RANK", 0)), int(os.environ.get("WORLD_SIZE", 1))
    if args.experts > 1 and world > 1:
        parser.error("run each expert bank in one process")
    device = torch.device("cuda", int(os.environ.get("LOCAL_RANK", 0))) if args.device == "cuda" else torch.device("cpu")
    if world > 1 and device.type == "cpu":
        parser.error("distributed training requires CUDA")
    configure(device, args.threads, deterministic=False)
    if world > 1:
        dist.init_process_group("nccl", device_id=device, timeout=timedelta(seconds=120))
    train(args, device, rank, world)
    if world > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
