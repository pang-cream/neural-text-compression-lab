"""Entropy-code the unknown quotient with the network's entire distribution."""
import ctypes
from pathlib import Path

import numpy as np
import torch

BLOCK = 2048
SCALE = 32768


def cumulative(scores):
    """Integer CDF in token order. Rounding surplus goes to the first quotient."""
    classes = scores.shape[-1]
    if not 2 <= classes <= 512:
        raise ValueError("rANS requires between 2 and 512 quotients per code")
    probs = torch.softmax(scores, dim=-1, dtype=torch.float32)
    counts = (probs * (SCALE - classes)).to(torch.int32) + 1
    prefix = torch.cumsum(counts, dim=-1, dtype=torch.int32)
    full = prefix[..., :-1] + (SCALE - prefix[..., -1:])
    return full.transpose(0, 1).contiguous().view(-1, classes - 1).to(torch.int16).cpu().numpy().view("<u2")


class QuotientStream:
    """One continuous stream of independent length-prefixed rANS blocks."""

    def __init__(self, length, bits, threads, *, actual=None, payload=None, wide=False,
                 temperature=1., symbols=None):
        if (actual is None) == (payload is None) or not bits:
            raise ValueError("Supply a hinted model and exactly one input to rANS")
        library = Path(__file__).resolve().parent / "work" / "build" / "bridge_rans.so"
        if not library.is_file():
            raise RuntimeError("Build work/build/bridge_rans.so before using --correction rans")
        if not .1<=temperature<=10.:
            raise ValueError("Temperature outside bounds")
        lib = ctypes.CDLL(str(library))
        self.run = lib.quotient_wide if wide else lib.quotient_rans
        self.block, self.overhead = (262144,8) if wide else (BLOCK,6)
        self.symbols, self.temperature = symbols if wide else None, temperature
        self.run.argtypes = [
            np.ctypeslib.ndpointer("<u2", ndim=2, flags="C_CONTIGUOUS"),
            ctypes.c_int, ctypes.c_int,
            np.ctypeslib.ndpointer("<u2", ndim=1, flags="C_CONTIGUOUS"),
            np.ctypeslib.ndpointer("u1", ndim=1, flags="C_CONTIGUOUS"),
            ctypes.c_size_t, ctypes.c_int, ctypes.c_int]
        self.run.restype = ctypes.c_int
        self.encoding = actual is not None
        self.bits, self.threads = bits, threads
        self.offset = self.consumed = 0
        if self.encoding:
            self.values = np.ascontiguousarray(actual >> bits, dtype="<u2")
            self.data = bytearray()
        else:
            self.values = np.empty(length, dtype="<u2")
            self.data = np.frombuffer(payload, dtype="u1")

    def push(self, scores, hints=None):
        if self.symbols is not None:
            scores=scores.float().clone()
            if hints is not None:
                invalid = hints + ((scores.shape[-1]-1) << self.bits) >= self.symbols
                scores[..., -1].masked_fill_(invalid, -torch.inf)
        if self.temperature!=1.:
            scores=scores.float()/self.temperature
        self.push_cdf(cumulative(scores))

    def push_cdf(self, cdf):
        rows = min(len(cdf), self.values.size - self.offset)
        if rows <= 0:
            raise ValueError("Unexpected extra predictions")
        if self.encoding:
            buf = np.empty(((rows + self.block - 1) // self.block) * (2*self.block+self.overhead), dtype="u1")
        else:
            buf = self.data[self.consumed:]
        used = self.run(cdf, rows, cdf.shape[1], self.values[self.offset:], buf, len(buf),
                        self.threads, self.encoding)
        if used <= 0:
            raise ValueError("rANS quotient stream or prediction distribution is invalid")
        if self.encoding:
            self.data.extend(buf[:used].tobytes())
        self.offset += rows
        self.consumed += used

    def finish(self, hints):
        if self.offset != len(self.values) or self.consumed != len(self.data):
            raise ValueError("Unexpected rANS quotient count or stream length")
        if self.encoding:
            return bytes(self.data)
        return (self.values << self.bits) | hints
