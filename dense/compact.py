"""Small lossless representations of vocabulary, permutations and model tensors.

No external language resources or tables are required by any of these paths.
Each format explicitly carries the selected encoding and decoding sequence.
"""
import ctypes as ct
from functools import lru_cache
import lzma
from pathlib import Path
import struct
from tempfile import TemporaryDirectory
import zlib

import numpy as np
import zstandard as zstd

BUILD = Path(__file__).resolve().parents[1] / "work" / "build"


@lru_cache
def library():
    fn = ct.CDLL(str(BUILD/"catalog.so")).brg_catalog
    fn.argtypes = (ct.c_char_p, ct.c_int, ct.c_void_p, ct.c_int, ct.c_int, ct.c_int)
    fn.restype = ct.c_int
    return fn


def coding(values, mode, *, weights=False, payload=None):
    encode = payload is None
    if (not 0 < len(values) <= (2**31-1 if weights else 65535) or not 0 <= mode <= 2
            or values.dtype != ("u1" if weights else "<u2") or not values.flags.c_contiguous
            or not values.flags.writeable):
        raise ValueError("Invalid catalog input")
    with TemporaryDirectory(dir=BUILD, prefix="catalog-") as tmp:
        path = Path(tmp)/"stream"
        if not encode:
            path.write_bytes(payload)
        if library()(bytes(path), int(encode), values.ctypes.data, len(values), int(weights), mode):
            raise ValueError("Invalid catalog or parameter stream")
        return path.read_bytes() if encode else values


def pack_values(values, weights=False):
    data = np.array(values, dtype="u1" if weights else "<u2", order="C", copy=True)
    out = min((bytes([mode])+coding(data,mode,weights=weights) for mode in range(3)), key=len)
    if not np.array_equal(unpack_values(out,len(data),weights),values):
        raise ValueError("Catalog validation failed")
    return out


def unpack_values(data, n, weights=False):
    if not data or not 0 < n <= (2**30 if weights else 65535):
        raise ValueError("Invalid catalog size")
    result = np.zeros(n,dtype="u1" if weights else "<u2")
    return coding(result, data[0], weights=weights, payload=data[1:])


def small_blob(data):
    candidates = (b"R"+data, b"D"+zlib.compress(data,9), b"L"+lzma.compress(data, preset=6),
                  b"Z"+zstd.ZstdCompressor(level=19).compress(data))
    return min(candidates, key=len)


def read_blob(data):
    if data[:1] == b"R":
        return data[1:]
    if data[:1] == b"D":
        return zlib.decompress(data[1:])
    if data[:1] == b"L":
        return lzma.decompress(data[1:])
    if data[:1] == b"Z":
        return zstd.ZstdDecompressor().decompress(data[1:],allow_extra_data=False)
    raise ValueError("Unknown catalog compression")


def pack_vocab(vocab):
    if (not 0 < len(vocab) <= 65535 or int(vocab.max()) > 0x10ffff
            or len(np.unique(vocab)) != len(vocab)):
        raise ValueError("Invalid Unicode vocabulary")
    present = np.zeros(int(vocab.max())+1, dtype="u1")
    present[vocab] = 1
    subset = small_blob(np.packbits(present,bitorder="little").tobytes())
    order = np.searchsorted(np.flatnonzero(present),vocab).astype("<u2")
    return struct.pack("<I",len(subset))+subset+pack_values(order)


def unpack_vocab(data, n):
    size, = struct.unpack_from("<I",data)
    bitmap = np.frombuffer(read_blob(data[4:4+size]),dtype="u1")
    if len(bitmap) > 0x110000//8:
        raise ValueError("Excess vocabulary bitmap")
    subset = np.flatnonzero(np.unpackbits(bitmap, bitorder="little")).astype("<u4")
    if len(subset) != n:
        raise ValueError("Vocabulary bitmap and entry count differ")
    return subset[unpack_values(data[4+size:],n)]


def pack_index(raw):
    n, small = struct.unpack_from("<HB",raw)
    if not n or small>1 or len(raw)!=3+n*(4 if small else 6):
        raise ValueError("Bad article lengths")
    lengths = np.frombuffer(raw[3:-2*n],dtype="u1").reshape(n,-1)
    blob = min((b"r"+small_blob(lengths.tobytes()),
                b"t"+small_blob(lengths.T.tobytes())),key=len)
    perm = np.frombuffer(raw[-2*n:],"<u2")
    return raw[:3]+struct.pack("<I",len(blob))+blob+pack_values(perm)


def unpack_index(data):
    n, small, size = struct.unpack_from("<HBI",data)
    if small>1 or not n or data[7:8] not in (b"r",b"t"):
        raise ValueError("Invalid compact index")
    lengths = read_blob(data[8:7+size])
    if len(lengths)!=n*(2 if small else 4):
        raise ValueError("Invalid article lengths")
    if data[7:8]==b"t":
        lengths=np.frombuffer(lengths,dtype="u1").reshape(-1,n).T.tobytes()
    return data[:3]+lengths+unpack_values(data[7+size:],n).tobytes()


def pack_parameters(raw, params):
    start=len(raw)-params
    if start<=0 or start%2 or params<=0:
        raise ValueError("Use a symbol layout with FP16 row peaks")
    peaks=np.frombuffer(raw[:start],dtype="u1").reshape(-1,2)
    scale=small_blob(peaks.T.tobytes())
    values=pack_values(np.frombuffer(raw[start:],dtype="u1"),True)
    return struct.pack("<II",params,len(scale))+scale+values


def unpack_parameters(data):
    n,size=struct.unpack_from("<II",data)
    peaks=np.frombuffer(read_blob(data[8:8+size]),dtype="u1").reshape(2,-1)
    return peaks.T.tobytes()+unpack_values(data[8+size:],n,True).tobytes()


def zdecode(data):
    return zstd.ZstdDecompressor().decompress(data,allow_extra_data=False)


def index_bytes(spec,parts):
    if "order" not in parts:
        return b""
    return (unpack_index(parts["order"]) if "order" in spec.get("compact",[])
            else lzma.decompress(parts["order"]))


def vocab_array(spec,parts):
    return (unpack_vocab(parts["vocab"],spec["symbols"]) if "vocab" in spec.get("compact",[])
            else np.frombuffer(zdecode(parts["vocab"]), dtype="<u4"))


def parameter_bytes(spec,parts,key):
    if key in spec.get("compact",[]):
        return unpack_parameters(parts[key])
    return zdecode(parts[key]) if spec.get("compress_weights") else parts[key]


def hint_permutation(spec,parts,n):
    if "hint_map" in spec.get("compact",[]):
        return unpack_values(parts["hint_map"],n)
    return np.frombuffer(lzma.decompress(parts["hint_map"]),dtype="<u2")


def shrink(spec, parts, report):
    if "compact" in spec:
        raise ValueError("Archive was already compacted")
    done=[]
    before={k:len(v) for k,v in parts.items()}

    def keep(key,new,verify):
        if len(new)+len(key)+3 >= len(parts[key]):
            return
        if not verify(new):
            raise ValueError(f"Lossy section transform for {key}")
        parts[key]=new
        done.append(key)

    if "vocab" in parts:
        vocab=vocab_array(spec,parts)
        keep("vocab",pack_vocab(vocab),lambda p:np.array_equal(unpack_vocab(p,len(vocab)),vocab))
    if "order" in parts:
        raw=index_bytes(spec,parts)
        keep("order",pack_index(raw),lambda p:unpack_index(p)==raw)
    if "hint_map" in parts:
        raw=lzma.decompress(parts["hint_map"])
        keep("hint_map",pack_values(np.frombuffer(raw,"<u2")),
             lambda p:unpack_values(p,len(raw)//2).tobytes()==raw)
    if spec.get("weight_layout")=="symbols":
        for key,cfg in (("weights","train"), ("stream_weights","stream_train")):
            if key in parts and cfg in report:
                raw=parameter_bytes(spec,parts,key)
                count=report[cfg]["params"]
                if len(raw)>count and (len(raw)-count)%2==0:
                    keep(key,pack_parameters(raw,count),lambda p:unpack_parameters(p)==raw)
    report["section_bytes_before_compaction"]=before
    spec["compact"]=done
