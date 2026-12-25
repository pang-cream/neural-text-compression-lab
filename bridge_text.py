"""Fused parallel UTF-8 expansion for BRIDGE01 archives."""
import ctypes
from pathlib import Path

import numpy as np


def restore_utf8(vocab, tokens, marker_id, dictionary, packed, size, threads):
    library = Path(__file__).resolve().parent / "work" / "build" / "bridge_text.so"
    if not library.is_file():
        raise RuntimeError("Build work/build/bridge_text.so before using --fast-utf8")
    native = ctypes.CDLL(str(library)).restore_utf8
    u16 = np.ctypeslib.ndpointer("<u2", ndim=1, flags="C_CONTIGUOUS")
    u32 = np.ctypeslib.ndpointer("<u4", ndim=1, flags="C_CONTIGUOUS")
    u8 = np.ctypeslib.ndpointer("u1", ndim=1, flags="C_CONTIGUOUS")
    size_type = ctypes.c_size_t
    native.argtypes = [u16, size_type, u32, size_type, ctypes.c_int, u32, size_type,
                       u16, size_type, u8, u8, size_type, ctypes.c_int]
    native.restype = ctypes.c_int64
    words = np.frombuffer(dictionary, dtype="<u4")
    codes = np.frombuffer(packed, dtype="<u2")
    if size < 0 or size > 4 * (len(tokens) + len(codes)):
        raise ValueError("Invalid expanded byte count")
    normalized = np.empty(len(tokens) * 4, dtype="u1")
    raw = np.empty(size, dtype="u1")
    length = native(tokens, len(tokens), vocab, len(vocab), marker_id, words, len(words),
                    codes, len(codes), normalized, raw, size, threads)
    if length < 0:
        raise ValueError("Invalid UTF-8 token, separator sequence or expanded length")
    return memoryview(normalized)[:length], memoryview(raw)
