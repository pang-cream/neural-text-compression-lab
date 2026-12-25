"""Fit a larger decision margin on a frozen recurrent representation.

Either the output matrix or an added position projection changes. The latter
uses global positions for repeated or low-diversity visible inputs. No per-error
locations, labels or fitted feature rows are saved in a checkpoint.
"""
import argparse
from copy import deepcopy
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F

from bridge_inference import address_ids, device_for, load_model, pack_model
from bridge_model import expert_ranges
from context_codec import build_model
from context_model import block_count, corpus_tokens
from model import configure, peak_mib, synchronize
from train import save_checkpoint


def extract(net, anchors, n, first, batch, device):
    slots = net.hole_pos.numel()
    rows = (len(anchors) + slots - 1) // slots
    padded = (rows + batch - 1) // batch * batch
    x = np.full(padded * slots, net.symbols, dtype="i4")
    x[:len(anchors)] = anchors
    x = torch.from_numpy(x.reshape(-1, batch, slots)).to(device)
    ids = address_ids(net, anchors, padded, first, device).view(-1, batch)
    hidden = []
    for values, numbers in zip(x, ids, strict=True):
        latent = net.anchor_features(values, numbers)
        hidden.append(latent.transpose(0, 1).reshape(-1, latent.shape[-1]))
    return torch.cat(hidden)[:n], ids.flatten()[:rows]


def rounded(weights, precision):
    matrix = weights.half()
    if precision == "fp16":
        return matrix
    limit = (1 << (int(precision[3:]) - 1)) - 1
    temp = matrix.float()
    scales = temp.abs().amax(dim=1, keepdim=True) / limit
    scales.masked_fill_(scales == 0, 1)
    return ((temp / scales).round_().clamp_(-limit, limit) * scales).half()


def constraints(net, logits, truth, margin):
    """One violated linear constraint at a time for each hidden vector."""
    rare = truth >= net.direct
    coarse = torch.where(rare, net.direct + (truth - net.direct) // net.base, truth)
    primary = logits[:, :net.primary]
    score = primary.gather(1, coarse[:, None]).flatten().float()
    primary.scatter_(1, coarse[:, None], -torch.inf)
    other, wrong = primary.max(dim=1)
    deficit = other.float() - score + margin
    if net.rare_groups:
        fine = logits[:, net.primary:]
        low = (truth - net.direct) % net.base
        fine_score = fine.gather(1, low[:, None]).flatten().float()
        fine_cost = fine.float().logsumexp(1) - fine_score
        fine.scatter_(1, low[:, None], -torch.inf)
        rival, rival_id = fine.max(dim=1)
        fine_deficit = rival.float() - fine_score + margin
        fix_fine = rare & (fine_deficit > 0)
        # A rare character's log probability is the sum of its group and
        # within-group log probabilities. Reserve room for that second term.
        deficit = deficit + torch.where(rare, fine_cost, 0.)
        return (torch.where(fix_fine, net.primary + low, coarse),
                torch.where(fix_fine, net.primary + rival_id, wrong),
                torch.where(fix_fine, fine_deficit, deficit))
    return coarse, wrong, deficit


def scan(net, features, truth, weights, margin):
    errors = torch.zeros((), dtype=torch.long, device=truth.device)
    masks = []
    for begin in range(0, len(truth), 65536):
        rows = slice(begin, begin + 65536)
        scores = F.linear(features[rows], weights, net.output.bias)
        miss = net.predict_scores(scores) != truth[rows]
        errors += miss.sum()
        _, _, gaps = constraints(net, scores, truth[rows], margin)
        masks.append((gaps > 0) | miss)
    return int(errors), torch.nonzero(torch.cat(masks)).flatten()


def fit(net, features, truth, master, args):
    """Mini-batch projections onto active separating half spaces."""
    best = None
    history = []
    for step in range(args.rounds + 1):
        weight = rounded(master, args.precision)
        errors, active = scan(net, features, truth, weight, args.margin)
        history.append((errors, len(active)))
        if best is None or history[-1] < best:
            best = history[-1]
            solution = master.clone()
        if args.verbose:
            print(json.dumps(dict(round=step, errors=errors, active=len(active))), flush=True)
        if step == args.rounds or not len(active):
            break
        # Leave passing samples in the next full scan, not in the update set.
        x = features[active]
        target = truth[active]
        norm = x.float().square().sum(1).clamp_min_(1.)
        for _ in range(args.inner):
            order = torch.randperm(len(active), device=x.device)
            for rows in order.split(args.update_batch):
                a = x[rows]
                scores = F.linear(a, rounded(master, args.precision), net.output.bias)
                pos, neg, gap = constraints(net, scores, target[rows], args.margin)
                diff = torch.zeros_like(scores, dtype=torch.float32)
                diff.scatter_(1, pos[:, None], 1.)
                diff.scatter_(1, neg[:, None], -1.)
                diff *= (gap > 0)[:, None]
                counts = diff.abs().sum(0)
                damping = (counts[pos] + counts[neg]).clamp_min_(2).sqrt()
                scale = args.rate * gap.clamp_min_(0) / (norm[rows] * damping)
                master.addmm_(diff.T, a.float() * scale[:, None])
    return solution, history


def fit_projection(net, features, truth, addresses, args):
    """Project deterministic signs into the frozen readout's hidden space."""
    selected = torch.nonzero(addresses >= 0).flatten()
    slots = net.hole_pos.numel()
    keep = (addresses >= 0).repeat_interleave(slots)[:len(truth)]
    # The unselected examples are invariant under this projection.
    stable = 0
    if (~keep).any():
        stable, _ = scan(net, features[~keep], truth[~keep], net.output.weight, args.margin)
    master = net.projection.weight.float().clone()
    if not len(selected):
        return master, [(stable, 0)]
    base, labels = features[keep], truth[keep]
    code = net.fixed_signs(addresses[selected], base.dtype).transpose(0, 1)
    code = code.reshape(-1, args.address_width)[:len(base)]
    best, history = None, []
    weight = net.output.weight
    for step in range(args.rounds + 1):
        y = base + F.linear(code, rounded(master, args.precision))
        errors, active = scan(net, y, labels, weight, args.margin)
        history.append((stable + errors, len(active)))
        if best is None or history[-1] < best:
            best = history[-1]
            solution = master.clone()
        if args.verbose:
            print(json.dumps(dict(round=step, stable=stable, errors=errors, active=len(active))), flush=True)
        if step == args.rounds or not len(active):
            break
        for _ in range(args.inner):
            order = active[torch.randperm(len(active), device=active.device)]
            for rows in order.split(args.update_batch):
                signs = code[rows]
                latent = base[rows] + F.linear(signs, rounded(master, args.precision))
                scores = net.output(latent)
                pos, neg, gap = constraints(net, scores, labels[rows], args.margin)
                # Orthogonal projection onto a violated multiclass margin constraint.
                direction = weight[pos].float() - weight[neg].float()
                norm = direction.square().sum(1).clamp_min_(1e-8) * args.address_width
                scale = args.rate * gap.clamp_min_(0) / norm
                master.addmm_(direction.T, signs.float() * scale[:, None])
    return solution, history


@torch.no_grad()
def refine(args):
    torch.manual_seed(args.seed)
    device = device_for(args.device)
    configure(device, args.threads, deterministic=True)
    manifest, _, _, ids = corpus_tokens(args.source)
    checkpoint = torch.load(args.initial, map_location="cpu", weights_only=True)
    spec = checkpoint["spec"].copy()
    if (manifest["sha256"] != checkpoint["source_sha256"] or spec.get("architecture") != "bridge"
            or spec.get("hint_bits") or checkpoint.get("vocabulary_order")):
        raise ValueError("Use an unhinted bridge fitted to this exact text")
    if args.duplicate_signal:
        if spec.get("block_signal") or spec.get("position_signal"):
            raise ValueError("Start from a model without address signals")
        spec.update(position_signal=args.duplicate_signal, duplicate_signal=True)
    if args.address_width:
        spec.update(address_width=args.address_width)
    source = build_model(spec, {"threads": args.threads, "dtype": "fp32"}, device)
    missing, extra = source.load_state_dict(checkpoint["state"], strict=False)
    if extra or any(not key.endswith("projection.weight") for key in missing):
        raise ValueError("Incompatible input checkpoint")
    parameters = sum(p.numel() for p in source.parameters())
    previous = checkpoint["train"]
    del checkpoint
    blocks = block_count(len(ids), spec["block"])
    experts = spec.get("experts", 1)
    if args.expert is not None and not 0 <= args.expert < experts:
        raise ValueError("Expert index out of range")
    networks = source if experts > 1 else [source]
    bounds = expert_ranges(blocks, experts)
    start = time.perf_counter()
    results = []
    tracking = None
    if args.publish:
        import swanlab
        tracking = swanlab.init(project=args.project, workspace=args.workspace, mode="cloud",
                                log_dir="work/logs/swanlab", experiment_name=args.output.stem,
                                config=dict(**spec, precision=args.precision, batch=args.batch,
                                            rounds=args.rounds, inner=args.inner, margin=args.margin,
                                            init=args.initial.name, params=parameters))
    for i, (network, (first, end)) in enumerate(zip(networks, bounds, strict=True)):
        if args.expert is not None and args.expert != i:
            continue
        section = ids[first*spec["block"]:end*spec["block"]]
        model = deepcopy(network).half().eval()
        layout = "symbols" if args.precision == "int7" else "packed"
        load_model(model, pack_model(model, args.precision, layout=layout), args.precision, layout=layout)
        model.to(device)
        model.recurrent.flatten_parameters()
        actual = torch.from_numpy(section[1::2].astype("int64")).to(device)
        features, addresses = extract(model, section[::2], len(actual), first, args.batch, device)
        before_fit = None
        if args.address_width:
            if args.fit_unselected:
                unselected = (addresses < 0).repeat_interleave(model.hole_pos.numel())[:len(actual)]
                # The shared head update below can change predictions even in
                # the addressed set. Measure the deployed initial weights first.
                start_features = features
                if torch.count_nonzero(model.projection.weight):
                    start_features = features.clone()
                    selected = addresses[addresses >= 0]
                    phi = model.fixed_signs(selected, features.dtype).transpose(0, 1)
                    phi = phi.reshape(-1, args.address_width)[:int((~unselected).sum())]
                    start_features[~unselected] += model.projection(phi)
                before_fit, _ = scan(model, start_features, actual, model.output.weight, args.margin)
                del start_features
                if unselected.any():
                    x, y = features[unselected], actual[unselected]
                    initial, _ = scan(model, x, y, model.output.weight, args.margin)
                    if initial:
                        start_weight = network.output.weight.detach().clone().to(device)
                        fitted, updates = fit(model, x, y, start_weight, args)
                        network.output.weight.copy_(fitted.cpu())
                        model.output.weight.copy_(rounded(fitted, args.precision))
                        print(json.dumps(dict(expert=i, unselected_before=initial,
                                              unselected_after=min(updates)[0])), flush=True)
                    del x, y
            weights, history = fit_projection(model, features, actual, addresses, args)
            network.projection.weight.copy_(weights.cpu())
        else:
            weights, history = fit(model, features, actual, network.output.weight.detach().clone().to(device), args)
            network.output.weight.copy_(weights.cpu())
        stats = dict(expert=i, targets=len(actual), addressed_blocks=int((addresses >= 0).sum()),
                     before=history[0][0] if before_fit is None else before_fit,
                     after=min(history)[0], scans=len(history), remaining_margin=min(history)[1])
        print(json.dumps(stats), flush=True)
        results.append(stats)
        if tracking:
            tracking.log(dict(before=stats["before"], after=stats["after"]), step=i+1)
        del model, features, weights
    synchronize(device)
    duration = time.perf_counter() - start
    before = sum(x["before"] for x in results)
    after = sum(x["after"] for x in results)
    print(json.dumps(dict(before=before, after=after, seconds=duration, peak_gpu_MiB=peak_mib(device))), flush=True)
    if args.expert is None:
        train = dict(previous)
        train["params"] = parameters
        train.update(refinement=dict(seconds=duration, precision=args.precision, initial=args.initial.name,
                                     margin=args.margin, rounds=args.rounds, inner=args.inner, batch=args.batch,
                                     update_batch=args.update_batch, rate=args.rate, peak_gpu_MiB=peak_mib(device),
                                     fit_unselected=args.fit_unselected, before=before, after=after, reports=results))
        save_checkpoint(args.output, source, spec, manifest["sha256"], train)
    if tracking:
        tracking.finish()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("initial", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--expert", type=int, help="one expert for diagnostics, never save a partial checkpoint")
    parser.add_argument("--precision", choices=("fp16", "int8", "int7", "int6", "int5", "int4"), default="int8")
    parser.add_argument("--batch", type=int, default=2048)
    parser.add_argument("--rounds", type=int, default=12)
    parser.add_argument("--inner", type=int, default=12)
    parser.add_argument("--update-batch", type=int, default=32)
    parser.add_argument("--margin", type=float, default=0.5)
    parser.add_argument("--rate", type=float, default=0.6)
    parser.add_argument("--duplicate-signal", type=float, default=0.)
    parser.add_argument("--address-width", type=int, default=0,
                        help="fit a position projection on repeated or low-diversity anchor blocks")
    parser.add_argument("--fit-unselected", action="store_true",
                        help="first adjust the shared output matrix for errors on other blocks")
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--verbose", action="store_true")
    parser.add_argument("--publish", action="store_true")
    parser.add_argument("--project", default="Interesting")
    parser.add_argument("--workspace", default="pang_cream")
    args = parser.parse_args()
    if (args.output.resolve().is_relative_to(args.source.resolve())
            or args.output.resolve() == args.initial.resolve()):
        parser.error("Choose a separate output checkpoint")
    if (min(args.threads, args.batch, args.rounds, args.inner, args.update_batch) <= 0
            or not 0 < args.rate <= 1 or not 0 <= args.duplicate_signal <= 4 or not 0 < args.margin <= 10):
        parser.error("Invalid optimization settings")
    if args.expert is not None and args.publish:
        parser.error("Publish full refinements only")
    if args.address_width and args.duplicate_signal:
        parser.error("Choose either an input address signal or an output projection")
    if args.fit_unselected and not args.address_width:
        parser.error("Use --address-width with --fit-unselected")
    refine(args)


if __name__ == "__main__":
    main()
