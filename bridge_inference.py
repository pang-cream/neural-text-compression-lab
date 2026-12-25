"""Quantized recurrent predictors and deterministic batched inference."""
import time

import numpy as np
import torch

from context_codec import read_weights, weight_data
from model import DTYPES, synchronize


def device_for(name):
    return torch.device("cuda", 0) if name == "cuda" else torch.device("cpu")


def weight_group(name, param):
    if param.ndim == 1:
        return "vectors"
    prefix, _, rest = name.partition(".")
    if prefix.isdecimal():
        name = rest
    return name.removesuffix("_reverse")


def formats(model, precision, plan):
    if plan is not None:
        keys = {weight_group(name, p) for name, p in model.named_parameters()}
        if keys != set(plan) or not all(bits in (4, 5, 6, 7, 8) for bits in plan.values()):
            raise ValueError("Weight plan does not match this network")
    for name, param in model.named_parameters():
        if plan is None:
            yield param, precision
        else:
            yield param, f"int{plan[weight_group(name, param)]}"


def pack_model(model, precision, plan=None, layout="packed"):
    if precision == "fp16":
        return weight_data(model)
    pieces, peaks = [], []
    for param, precision in formats(model, precision, plan):
        limit = {"int8": 127, "int7": 63, "int6": 31, "int5": 15, "int4": 7}[precision]
        rows = param.shape[0] if param.ndim > 1 else 1
        matrix = param.detach().float().view(rows, -1)
        peak = matrix.abs().amax(1, keepdim=True)
        scale = peak / limit
        scale.masked_fill_(scale == 0, 1)
        quantized = (matrix / scale).round().clamp(-limit, limit).to(torch.int8).numpy().ravel()
        if layout == "symbols":
            # The encoder starts with FP16 weights. The absolute peak is
            # exactly representable and recovers the very same FP32 scale.
            if param.dtype != torch.float16:
                raise ValueError("Symbol layout expects FP16 source weights")
            peaks.append(peak.numpy().astype("<f2").tobytes())
            pieces.append(quantized.tobytes())
            continue
        if layout != "packed" or precision == "int7":
            raise ValueError("Use the symbol layout for seven-bit quantization")
        if precision == "int6":
            padded = np.zeros(((len(quantized) + 3) // 4) * 4, dtype=np.uint8)
            padded[:len(quantized)] = quantized + 31
            a, b, c, d = padded.reshape(-1, 4).T
            quantized = np.stack((a | (b << 6), (b >> 2) | (c << 4), (c >> 4) | (d << 2)), axis=1)
        elif precision == "int5":
            padded = np.zeros(((len(quantized) + 7) // 8) * 8, dtype=np.uint8)
            padded[:len(quantized)] = quantized + 15
            a, b, c, d, e, f, g, h = padded.reshape(-1, 8).T
            quantized = np.stack((a | (b << 5), (b >> 3) | (c << 2) | (d << 7),
                                  (d >> 1) | (e << 4), (e >> 4) | (f << 1) | (g << 6),
                                  (g >> 2) | (h << 3)), axis=1)
        elif precision == "int4":
            shifted = (quantized + 7).astype(np.uint8)
            quantized = shifted[::2].copy()
            quantized[:len(shifted) // 2] |= shifted[1::2] << 4
        pieces.extend((scale.numpy().astype("<f4").tobytes(), quantized.tobytes()))
    return b"".join(peaks + pieces)


def load_model(model, data, precision, plan=None, layout="packed"):
    if precision == "fp16":
        read_weights(model, data, next(model.parameters()).dtype)
        return
    if layout not in ("packed", "symbols"):
        raise ValueError("Unknown weight layout")
    peak_offset = offset = 0
    if layout == "symbols":
        offset = 2 * sum(p.shape[0] if p.ndim > 1 else 1 for p in model.parameters())
        if offset + sum(p.numel() for p in model.parameters()) != len(data):
            raise ValueError("Incorrect symbol layout size")
    with torch.no_grad():
        for param, precision in formats(model, precision, plan):
            rows = param.shape[0] if param.ndim > 1 else 1
            size = param.numel()
            if layout == "symbols":
                limit = {"int8": 127, "int7": 63, "int6": 31, "int5": 15, "int4": 7}[precision]
                peak = np.frombuffer(data, dtype="<f2", count=rows, offset=peak_offset)
                peak_offset += 2 * rows
                scale = peak.astype("<f4") / np.float32(limit)
                scale[scale == 0] = 1
            else:
                scale = np.frombuffer(data, dtype="<f4", count=rows, offset=offset)
                offset += rows * 4
            if not np.all(np.isfinite(scale)) or np.any(scale <= 0):
                raise ValueError("Invalid weight scale")
            if layout == "symbols":
                values = np.frombuffer(data, dtype=np.int8, count=size, offset=offset)
                if values.min() < -limit or values.max() > limit:
                    raise ValueError("Weight value outside declared precision")
                offset += size
            elif precision == "int6":
                length = ((size + 3) // 4) * 3
                codes = np.frombuffer(data, dtype=np.uint8, count=length, offset=offset)
                a, b, c = codes.reshape(-1, 3).T
                values = np.stack((a & 63, (a >> 6) | ((b & 15) << 2),
                                   (b >> 4) | ((c & 3) << 4), c >> 2), axis=1)
                values = values.ravel()[:size].astype(np.int8) - 31
                offset += length
            elif precision == "int5":
                length = ((size + 7) // 8) * 5
                codes = np.frombuffer(data, dtype=np.uint8, count=length, offset=offset)
                a, b, c, d, e = codes.reshape(-1, 5).T
                values = np.stack((a & 31, (a >> 5) | ((b & 3) << 3), (b >> 2) & 31,
                                   (b >> 7) | ((c & 15) << 1), (c >> 4) | ((d & 1) << 4),
                                   (d >> 1) & 31, (d >> 6) | ((e & 7) << 2), e >> 3), axis=1)
                values = values.ravel()[:size].astype(np.int8) - 15
                offset += length
            elif precision == "int4":
                codes = np.frombuffer(data, dtype=np.uint8, count=(size + 1) // 2, offset=offset)
                values = np.empty(size, dtype=np.int8)
                values[::2] = codes & 15
                values[1::2] = codes[:size // 2] >> 4
                values -= 7
                offset += codes.size
            elif precision == "int8":
                values = np.frombuffer(data, dtype=np.int8, count=size, offset=offset)
                offset += size
            else:
                raise ValueError("Unsupported weight format")
            matrix = values.reshape(rows, -1) * scale[:, None]
            param.copy_(torch.from_numpy(matrix).reshape(param.shape))
    if offset != len(data):
        raise ValueError("Unexpected weight count")


def address_ids(network, anchors, rows, first_block, device):
    """Derive duplicate flags solely from visible inputs within this expert."""
    if not (network.duplicate_signal or network.address_width):
        return torch.arange(first_block, first_block + rows, device=device)
    slots = network.hole_pos.numel()
    n = (len(anchors) + slots - 1) // slots
    values = np.full(n * slots, network.embedding_rows, dtype="<u2")
    values[:len(anchors)] = anchors % network.embedding_rows
    keys = values.view(f"V{slots * 2}")
    _, inv, count = np.unique(keys, return_inverse=True, return_counts=True)
    result = ~np.arange(first_block, first_block + rows, dtype="<i8")
    active = count[inv.ravel()] > 1
    if network.address_width:
        # Ambiguous or low-diversity inputs, identified without access to any
        # missing character, error labels or a stored mask.
        sorted_rows = np.sort(values.reshape(n, slots), axis=1)
        distinct = 1 + np.count_nonzero(np.diff(sorted_rows, axis=1), axis=1)
        active |= 2 * distinct <= slots
    indices = np.flatnonzero(active[:rows])
    result[indices] = indices + first_block
    return torch.from_numpy(result).to(device)


def neural_predict(model, anchors, hints, gaps, spec, device, entropy=None, first_block=0):
    """Transfer integer inputs in batches so small free VRAM suffices on a shared GPU."""
    if gaps == 0:
        return np.empty(0, dtype="<u2"), 0.0
    whole = spec["model"]["architecture"] == "residue"
    slots = spec["model"]["block"] if whole else spec["model"]["block"] // 2
    if isinstance(model, torch.nn.ModuleList):
        from bridge_model import expert_ranges

        blocks = (len(anchors) + slots - 1) // slots
        output = np.empty(gaps, dtype="<u2")
        elapsed = 0.0
        for network, (first, end) in zip(model, expert_ranges(blocks, len(model)), strict=True):
            section = slice(first * slots, end * slots)
            auxiliary = hints[section] if hints is not None else None
            prediction, seconds = neural_predict(network, anchors[section], auxiliary,
                                                 output[section].size, spec, device, entropy, first)
            output[section] = prediction
            network.cpu()
            elapsed += seconds
        return output, elapsed
    batch = spec["batch"]
    chunk = batch * slots
    pad = ((gaps + chunk - 1) // chunk) * chunk
    if whole:
        x = torch.empty((pad // chunk, batch, 0), dtype=torch.int32)
    else:
        visible = np.full(max(pad, len(anchors)), model.symbols, dtype=np.int32)
        visible[:len(anchors)] = anchors
        x = torch.from_numpy(visible[:pad].reshape(-1, batch, slots))
    if hints is not None:
        if len(hints) != gaps or np.any(hints >= model.buckets):
            raise ValueError("Invalid low-bit stream")
        packed = np.full(pad, spec.get("hint_pad", 0), dtype=np.int32)
        packed[:gaps] = hints
        clue = torch.from_numpy(packed.reshape(-1, batch, slots))
    model.to(device, dtype=DTYPES[spec.get("compute", "fp16")])
    if model.recurrent is not None:
        model.recurrent.flatten_parameters()
    addressed = model.block_signal or model.position_signal or model.address_width
    if addressed:
        ids = address_ids(model, anchors, pad // slots, first_block, device).view(-1, batch)
    output = torch.empty((len(x), batch, slots), dtype=torch.int32, device=device)
    synchronize(device)
    start = time.perf_counter()
    with torch.inference_mode():
        for i, values in enumerate(x):
            hint = clue[i].to(device).T if hints is not None else None
            scores = model(values.to(device), ids[i] if addressed else None, hints=hint)
            guess = model.predict_scores(scores, hints=hint)
            output[i].copy_(guess.T)
            if entropy is not None:
                entropy.push(scores, hint)
        result = output.flatten()[:gaps].cpu().numpy().astype("<u2")
    return result, time.perf_counter() - start
