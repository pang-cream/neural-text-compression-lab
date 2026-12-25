"""Independent range Asymmetric Numeral System streams for causal low-bit codes."""
import ctypes
from pathlib import Path
import time

import numpy as np
import torch

from model import synchronize


def cuda_functions():
    lib = Path(__file__).resolve().parent / "work" / "build" / "stream_rans.so"
    if not lib.is_file():
        raise RuntimeError("Use make cuda to build the optional stream coder")
    kernel = ctypes.CDLL(str(lib))
    ptr, integer = ctypes.c_void_p, ctypes.c_int
    kernel.stream_step.argtypes = [ptr] * 9 + [integer] * 5 + [ptr]
    kernel.stream_step.restype = integer
    kernel.stream_pack.argtypes = [ptr] * 3 + [integer] * 3 + [ptr]
    kernel.stream_pack.restype = integer
    return kernel


def read_lengths(payload, count, block):
    if len(payload) < count * 2:
        raise ValueError("Missing rANS lengths")
    sizes = np.frombuffer(payload, dtype="<u2", count=count)
    if np.any(sizes < 4) or np.any(sizes > 3 * block + 4) or int(sizes.sum()) + 2 * count != len(payload):
        raise ValueError("Invalid sequence length or trailing bytes")
    return sizes


@torch.inference_mode()
def code_stream(net, device, length, batch, *, source=None, payload=None, cache_odds=None, align=1):
    """Use the same FP16 one-step GRU on both sides, resetting state per block."""
    if (source is None) == (payload is None):
        raise ValueError("Supply exactly one of the original or compressed low-bit codes")
    if device.type != "cuda":
        raise ValueError("The causal stream implementation requires CUDA")
    block, classes = net.block, net.classes
    if not (1 <= block <= 8192 and 1 <= batch <= 131072 and batch * block <= (1 << 27)
            and align in (1, 4, 8, 16, 32, 64, 128, 256)
            and 0 < length and classes in (256, 512, 1024, 2048)):
        raise ValueError("Requested stream configuration is out of range")
    kernel = cuda_functions()
    if cache_odds is not None:
        if len(cache_odds) != 8 or any(type(x) is not int or not 0 <= x <= 2 ** 20 for x in cache_odds):
            raise ValueError("Supply eight fixed-point cache weights in [0, 1048576]")
        odds = torch.tensor(cache_odds, dtype=torch.int32, device=device)
    if next(net.parameters()).dtype != torch.float16:
        raise ValueError("Expected a half-precision recurrent model")
    net.to(device).eval()
    net.gru.flatten_parameters()
    stream = torch.cuda.current_stream(device).cuda_stream
    count = (length + block - 1) // block
    encode = source is not None
    if encode:
        if len(source) != length or np.any(source >= classes) or np.any(source < 0):
            raise ValueError("Invalid uncompressed low-bit codes")
        chunks, sizes = [], []
    else:
        lengths = read_lengths(payload, count, block)
        cursor = 2 * count
        data = np.empty(length, dtype="<u2")
    synchronize(device)
    start = time.perf_counter()
    capacity = 3 * block + 4
    for head in range(0, count, batch):
        valid = min(count - head, batch)
        rows = (valid + align - 1) // align * align
        begin = head * block
        n = min(length - begin, valid * block)
        tokens = torch.zeros((block, rows), device=device, dtype=torch.int32)
        failed = torch.zeros(1, device=device, dtype=torch.int32)
        cache_ptrs = None, None
        if cache_odds is not None:
            history = torch.zeros((rows, 2048, 8), device=device, dtype=torch.int16)
            cache_ptrs = history.data_ptr(), odds.data_ptr()
        if encode:
            values = np.zeros(rows * block, dtype="<i4")
            values[:n] = source[begin:begin+n]
            tokens.copy_(torch.from_numpy(values.reshape(rows, block).T))
            intervals = torch.empty((block, rows, 2), device=device, dtype=torch.int32)
            pointers = (intervals.data_ptr(), None, None, None)
        else:
            offsets = np.zeros(rows + 1, dtype="<i4")
            np.cumsum(lengths[head:head+valid], out=offsets[1:valid+1])
            offsets[valid+1:] = offsets[valid]
            packed = np.frombuffer(payload, dtype="u1", count=int(offsets[-1]), offset=cursor)
            cursor += int(offsets[-1])
            packed = torch.from_numpy(packed.copy()).to(device)
            endpoints = torch.from_numpy(offsets).to(device)
            states = torch.zeros((rows, 2), device=device, dtype=torch.int32)
            pointers = (None, packed.data_ptr(), endpoints.data_ptr(), states.data_ptr())
        ids = torch.full((1, rows), classes, dtype=torch.int32, device=device)
        hidden = None
        for step in range(min(n, block)):
            logits, hidden = net(ids, hidden)
            if (not logits.is_contiguous() or logits.dtype != torch.float16
                    or logits.shape != (1, rows, classes)):
                raise ValueError("Unexpected stream logits format")
            err = kernel.stream_step(logits.data_ptr(), tokens.data_ptr(), *pointers, failed.data_ptr(), *cache_ptrs,
                                     rows, n, block, step, classes, stream)
            if err:
                raise RuntimeError(f"CUDA stream_step failed ({err})")
            ids = tokens[step:step+1]
        if failed.item():
            raise ValueError("Inconsistent causal probabilities or compressed low bits")
        if encode:
            dest = torch.empty((rows, capacity), device=device, dtype=torch.uint8)
            widths = torch.empty(rows, device=device, dtype=torch.int32)
            err = kernel.stream_pack(intervals.data_ptr(), dest.data_ptr(), widths.data_ptr(),
                                     rows, n, block, stream)
            if err:
                raise RuntimeError(f"CUDA stream_pack failed ({err})")
            widths = widths[:valid].cpu().numpy()
            if np.any(widths < 4) or np.any(widths > capacity):
                raise ValueError("Invalid stream interval")
            sizes.append(widths.astype("<u2").tobytes())
            buffer = dest[:valid].cpu().numpy()
            chunks.append(b"".join(memoryview(row)[-width:] for row, width in zip(buffer, widths, strict=True)))
        else:
            data[begin:begin+n] = tokens.T.contiguous().cpu().numpy().ravel()[:n]
    result = b"".join(sizes + chunks) if encode else data
    return result, time.perf_counter() - start
