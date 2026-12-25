"""Predict retained low IDs with a fixed GRU, then mix causal context probabilities."""
import ctypes as ct
from pathlib import Path
from tempfile import TemporaryDirectory
import time

import numpy as np
import torch

from model import synchronize

BUILD = Path(__file__).resolve().parents[1] / "work" / "build"


def backend(extended=False):
    lib = ct.CDLL(str(BUILD / ("causal_plus.so" if extended else "causal.so")))
    ptr = ct.c_void_p
    lib.brg_create.argtypes = [ct.c_char_p] + [ct.c_int]*6
    lib.brg_create.restype = ptr
    lib.brg_batch.argtypes = [ptr, ptr, ptr, ct.c_int]
    lib.brg_batch.restype = ct.c_int
    lib.brg_finish.argtypes = [ptr]
    lib.brg_finish.restype = ct.c_int
    return lib


@torch.inference_mode()
def code_mixed(net, device, length, batch, config, *, source=None, payload=None):
    """Interleave contiguous lanes and code only real symbols, never padding."""
    if (source is None) == (payload is None) or length <= 0 or not 1 <= batch <= 1024:
        raise ValueError("Provide a nonempty stream and 1 to 1024 lanes")
    if not 15 <= config["memory"] <= 29 or not 1 <= config["rate"] <= 500:
        raise ValueError("Invalid mixer configuration")
    classes, block = net.classes, net.block
    bits = classes.bit_length()-1
    if not (8 <= bits <= 12 and 1 << bits == classes and 1 <= block <= 131072):
        raise ValueError("Unsupported GRU configuration")
    encode = source is not None
    if encode and (len(source) != length or int(source.max()) >= classes):
        raise ValueError("Mismatched source or symbol count")
    # Split into equal lanes with the remainder assigned to the first ones.
    width, rem = divmod(length, batch)
    data = np.zeros((width + int(rem != 0), batch), dtype="<i4")
    split = (width+1)*rem
    if encode:
        if rem:
            data[:, :rem] = source[:split].reshape(rem, width+1).T
        data[:width, rem:] = source[split:].reshape(batch-rem, width).T
    features = config.get("features", 0)
    lib = backend(bool(features))
    net.to(device).eval()
    net.gru.flatten_parameters()
    synchronize(device)
    start = time.perf_counter()
    with TemporaryDirectory(dir=BUILD, prefix="mix-") as temp:
        archive = Path(temp) / "stream"
        if not encode:
            archive.write_bytes(payload)
        ptr = lib.brg_create(bytes(archive), encode, bits, batch, config["memory"], config["rate"], features)
        if not ptr:
            raise ValueError("Cannot initialize the arithmetic stream or context tables")
        try:
            for step, row in enumerate(data):
                if step % block == 0:
                    prev = torch.full((1, batch), classes, dtype=torch.int32, device=device)
                    hidden = None
                logits, hidden = net(prev, hidden)
                probs = logits.float().softmax(-1).contiguous().cpu()
                valid = batch if step < width else rem
                if lib.brg_batch(ptr, probs.data_ptr(), row.ctypes.data, valid):
                    raise ValueError("Truncated arithmetic stream or invalid probabilities")
                prev = torch.from_numpy(row).view(1, -1).to(device)
        finally:
            rc = lib.brg_finish(ptr)
        if rc:
            raise ValueError("Extra data or incomplete arithmetic stream")
        if encode:
            result = archive.read_bytes()
        else:
            result = np.empty(length, dtype="<u2")
            result[:split] = data[:, :rem].T.reshape(-1)
            result[split:] = data[:width, rem:].T.reshape(-1)
    return result, time.perf_counter()-start
