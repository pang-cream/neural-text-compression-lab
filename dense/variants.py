"""Reversibly factor script variants out of the language stream.

OpenCC is used ONLY to propose encoder groups. Their complete membership is
serialized through the output vocabulary and the group sizes. No dictionary
is needed by the decoder. The target text and its SHA-256 never change.
"""
import lzma
import struct
import ctypes as ct
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np


def split_alphabet(base, variants, extras, threshold):
    """Encoder only. The 1-bit decision per ambiguous base is stored explicitly."""
    if not 1<=threshold<=100:
        raise ValueError("Invalid threshold for the spelling mask")
    n=len(extras)
    total=np.bincount(base,minlength=n)
    alt=np.bincount(base[variants!=0],minlength=n)
    if threshold<=50:
        return (100*np.minimum(alt,total-alt)>=threshold*total) & (total>0)
    # Measure how well appearances of this character follow the dominant
    # neighbouring script. Exclude the current position from the estimate.
    keep=extras[base]>0
    codes=base[keep]
    alt_here=(variants[keep]!=0)
    candidate=(100*np.minimum(alt,total-alt)>=25*total)[codes]
    window=5
    def neighbours(indicator):
        prefix=np.empty(len(codes)+2*window+1,dtype=np.int32)
        prefix[:window+1]=0
        np.cumsum(indicator,dtype=np.int32,out=prefix[window+1:-window])
        prefix[-window:]=prefix[-window-1]
        return prefix[2*window+1:]-prefix[:-2*window-1]-indicator
    margin=2*neighbours(candidate & alt_here)-neighbours(candidate)
    confident=np.abs(margin)>=3
    agrees=confident & ((margin>0)==alt_here)
    exposure=np.bincount(codes[confident],minlength=n)
    hits=np.bincount(codes[agrees],minlength=n)
    return (exposure>0) & (100*hits>=threshold*exposure)


def fold(vocab, ids, kind="han"):
    import opencc
    converter = opencc.OpenCC("t2s")
    by_cp = {chr(code):i for i,code in enumerate(vocab)}
    freq = np.bincount(ids, minlength=len(vocab))
    leader = np.arange(len(vocab))
    for ch,i in by_cp.items():
        if kind == "case" and ch.isascii() and ch.isupper():
            canonical = ch.lower()
        else:
            canonical = converter.convert(ch)
        # Every group has a representative present in the source. Avoid
        # chaining mappings and keep non-canonical one-off forms separate.
        if canonical in by_cp and canonical != ch and converter.convert(canonical)==canonical:
            leader[i] = by_cp[canonical]
    groups = {}
    for i,parent in enumerate(leader):
        groups.setdefault(int(parent), []).append(i)
    for root,members in groups.items():
        if root not in members:
            raise ValueError("Non-canonical grouping")
        members.sort(key=lambda i: (i != root, -freq[i], i))
    roots = sorted(groups, key=lambda k:(-sum(freq[i] for i in groups[k]), k))
    extras = np.array([len(groups[k])-1 for k in roots],dtype="u1")
    if len(roots) + int(extras.sum()) != len(vocab):
        raise ValueError("Oversized alias group")
    order = roots + [i for k in roots for i in groups[k][1:]]
    new_vocab = vocab[order]
    base = np.empty(len(vocab),dtype="<u2")
    variants = np.empty(len(vocab),dtype="u1")
    for rank,k in enumerate(roots):
        base[groups[k]] = rank
        variants[groups[k]] = np.arange(len(groups[k]))
    return new_vocab, base[ids], variants[ids], extras


def restore_ids(base, variants, extras):
    if not len(extras) or int(base.max())>=len(extras) or len(base)!=len(variants):
        raise ValueError("Wrong number of base symbols or variants")
    if np.any(variants > extras[base]):
        raise ValueError("Variant outside group")
    begin = len(extras) + np.cumsum(extras,dtype="<u4") - extras
    mask = variants!=0
    full = base.copy()
    full[mask] = (begin[base[mask]] + variants[mask] - 1).astype("<u2")
    return full


def simple_encode(base, variants, extras):
    """One bit per ambiguous occurrence, plus the rarer alternate spellings."""
    presence = extras[base]
    flags = (variants[presence!=0]!=0)
    second = variants[(presence>1) & (variants!=0)] - 1
    bits = np.packbits(flags, bitorder="little")
    return lzma.compress(struct.pack("<I",len(extras)) + extras.tobytes() + bits.tobytes() + second.tobytes())


def simple_decode(base, data, symbols):
    raw = lzma.decompress(data)
    n, = struct.unpack_from("<I", raw)
    extras = np.frombuffer(raw,dtype="u1",count=n,offset=4)
    if not n or n+int(extras.sum())!=symbols or base.max()>=n:
        raise ValueError("Damaged variant catalog")
    presence = extras[base]
    mask = presence!=0
    count = np.count_nonzero(mask)
    size = (count+7)//8
    packed = np.frombuffer(raw,dtype="u1",count=size,offset=4+n)
    variants = np.zeros(len(base),dtype="u1")
    variants[mask] = np.unpackbits(packed,bitorder="little",count=count)
    alternate = (presence>1) & (variants!=0)
    second = np.frombuffer(raw,dtype="u1",offset=4+n+size)
    if np.count_nonzero(alternate) != len(second) or np.any(second >= presence[alternate]):
        raise ValueError("Wrong number of secondary aliases")
    variants[alternate] += second
    return restore_ids(base,variants,extras)


def code_style(lib, build, base, extras, groups, flags, memory, span, rate, payload=None):
    ptr = ct.c_void_p
    fn = lib.brg_styles
    fn.argtypes = [ct.c_char_p,ct.c_int,ptr,ct.c_uint32,ptr,ptr,ct.c_uint32,ptr,
                   ct.c_int,ct.c_int,ct.c_int]
    fn.restype = ct.c_int
    with TemporaryDirectory(dir=build, prefix="style-") as tmp:
        file = Path(tmp)/"stream"
        if payload is not None:
            file.write_bytes(payload)
        rc=fn(bytes(file),int(payload is None),base.ctypes.data,len(base),extras.ctypes.data,
              groups.ctypes.data,len(extras),flags.ctypes.data,memory,span,rate)
        if rc:
            raise ValueError(f"Style model failed ({rc})")
        if payload is None:
            return b"F"+file.read_bytes()


def variant_stream(base, vocab, memory, *, variants=None, extras=None, payload=None,
                   metrics=None, marker=30, span=None, rate=20, side=None, form_version=2,
                   raw_guesses=False, split=0):
    """Code all aliases from the known canonical sequence and previous decisions."""
    encode = payload is None
    if encode:
        variants = np.require(variants, dtype="u1", requirements=("C", "W"))
        extras = np.ascontiguousarray(extras, dtype="u1")
        catalog = lzma.compress(extras.tobytes())
    else:
        n, = struct.unpack_from("<I", payload)
        extras = np.frombuffer(lzma.decompress(payload[4:4+n]), dtype="u1")
        variants = np.zeros(len(base), dtype="u1")
    base = np.ascontiguousarray(base, dtype="<u2")
    if (not 0 < len(base) < 2**32 or not len(extras) or len(base) != len(variants)
            or len(extras)+int(extras.sum())!=len(vocab) or int(base.max())>=len(extras)):
        raise ValueError("Invalid spelling stream")
    groups = ((vocab[:len(extras)]>=97) & (vocab[:len(extras)]<=122)).astype("u1")
    build = Path(__file__).resolve().parents[1] / "work" / "build"
    extra_signature = []
    extra_arguments = []
    ptr = ct.c_void_p
    if span is None:
        lib = ct.CDLL(str(build/"variants.so"))
        fn = lib.brg_variants if metrics is None else lib.brg_variants_eval
    else:
        if not -4096 <= span <= 4096 or not 1 <= rate <= 100 or form_version not in (1,2,3,4,5):
            raise ValueError("Invalid spelling model parameters")
        labels = vocab[:len(extras)]
        han = ((labels>=0x3400)&(labels<=0x9fff)) | ((labels>=0x20000)&(labels<=0x323af))
        groups = np.where(groups,1,np.where(han,0,np.where((labels>=48)&(labels<=57),3,
                          np.where(labels==marker,4,5)))).astype("u1")
        lib = ct.CDLL(str(build/"forms.so"))
        fn = lib.brg_forms_ext if form_version==5 else lib.brg_forms
        data = None
        if form_version>=3:
            if span or side is None:
                raise ValueError("Split spellings need a stored character mask and span 0")
            ambiguous = extras!=0
            if encode:
                reliable=split_alphabet(base,variants,extras,split)
                prefix=b"P" if form_version==5 else b"S"
                side["style"]=prefix+np.packbits(reliable[ambiguous],bitorder="little").tobytes()
            packed=side["style"]
            size=1+(int(ambiguous.sum())+7)//8
            if form_version==5:
                if packed[:1]!=b"P" or len(packed)<size+(0 if encode else 4):
                    raise ValueError("Invalid pair stream")
                paired=packed[size:]
                packed=packed[:size]
            elif packed[:1]!=b"S" or len(packed)!=size:
                raise ValueError("Invalid spelling mask")
            flags=np.zeros(len(extras),dtype="u1")
            flags[ambiguous]=np.unpackbits(np.frombuffer(packed[1:],dtype="u1"),
                                           bitorder="little",count=int(ambiguous.sum()))
            data=flags.ctypes.data
        if span>0:
            if side is None:
                raise ValueError("Local majority flags must be stored in the archive")
            keep = extras[base]!=0
            count = int(keep.sum())
            num = (count+span-1)//span
            if encode:
                pos = np.arange(0,count,span,dtype=np.int32)
                alts = np.add.reduceat((variants[keep]!=0).astype("u1"),pos,dtype=np.int32)
                flags = (2*alts>np.minimum(count-pos,span)).astype("u1")
                simple = lzma.compress(np.packbits(flags,bitorder="little").tobytes())
                adaptive = code_style(lib,build,base,extras,groups,flags,memory,span,rate)
                side["style"] = min(simple,adaptive,key=len)
            elif side["style"][:1]==b"F":
                flags = np.zeros(num,dtype="u1")
                code_style(lib,build,base,extras,groups,flags,memory,span,rate,side["style"][1:])
            else:
                packed = lzma.decompress(side["style"])
                if len(packed)!=(num+7)//8:
                    raise ValueError("Wrong local majority length")
                flags = np.unpackbits(np.frombuffer(packed,dtype="u1"),bitorder="little",count=num)
            data = flags.ctypes.data
        extra_signature = [ct.c_int, ptr, ct.c_int, ct.c_int]
        extra_arguments = [span, data, rate, form_version]
    fn.argtypes = [ct.c_char_p, ct.c_int, ptr, ct.c_uint32, ptr, ptr, ct.c_uint32, ptr, ct.c_int]
    diagnostic = []
    if metrics is not None:
        guesses = np.empty_like(variants)
        diagnostic.append(guesses.ctypes.data)
        fn.argtypes += [ptr]
    elif span is not None:
        diagnostic.append(None)
        fn.argtypes += [ptr]
    fn.argtypes += extra_signature
    fn.restype = ct.c_int
    with TemporaryDirectory(dir=build, prefix="spell-") as tmp:
        stream = Path(tmp)/"spell"
        if form_version==5:
            pairfile=Path(tmp)/"pairs"
            if not encode:
                pairfile.write_bytes(paired)
            baseline=np.empty_like(variants) if metrics is not None else None
            pair_counts=np.zeros(4,dtype="<u4")
            fn.argtypes += [ct.c_char_p,ptr,ptr]
            extra_arguments += [bytes(pairfile),baseline.ctypes.data if baseline is not None else None,
                                pair_counts.ctypes.data]
        if not encode:
            stream.write_bytes(payload[4+n:])
        rc = fn(bytes(stream), int(encode), base.ctypes.data, len(base), extras.ctypes.data,
                groups.ctypes.data, len(extras), variants.ctypes.data, memory, *diagnostic, *extra_arguments)
        if rc:
            raise ValueError(f"Variant arithmetic coder failed ({rc})")
        if form_version==5 and encode:
            side["style"]+=pairfile.read_bytes()
        if metrics is not None:
            eligible = extras[base] != 0
            errors = int(np.count_nonzero(guesses != variants))
            total = int(eligible.sum())
            body = int(np.count_nonzero(vocab[base] != marker))
            if np.any((guesses != variants) & ~eligible):
                raise ValueError("A spelling outside the ambiguity set was changed")
            k = int(extras.max())+1
            counts = np.bincount(base.astype(np.int32)*k+variants,
                                 minlength=k*len(extras)).reshape(-1,k)
            metrics.update(positions=len(base), errors=errors, ambiguous=total,
                           accuracy=1-errors/len(base), ambiguous_accuracy=1-errors/total if total else None,
                           body_positions=body, body_accuracy=1-errors/body if body else None,
                           canonical_errors=int(np.count_nonzero(variants)),
                           majority_errors=int(len(base)-counts.max(1).sum()),
                           prediction_sha256=sha256(guesses).hexdigest())
            if form_version==5:
                before=int(np.count_nonzero(baseline!=variants))
                metrics.update(before_pairs_errors=before,before_pairs_accuracy=1-before/len(base),
                               before_pairs_prediction_sha256=sha256(baseline).hexdigest(),
                               pair_bytes=pairfile.stat().st_size, mask_bytes=size,
                               pair_count=int(pair_counts[0]),both_count=int(pair_counts[1]),
                               determined_positions=int(pair_counts[2]),pair_errors=int(pair_counts[3]))
                if not encode and not raw_guesses:
                    metrics["baseline_predictions"]=restore_ids(base,baseline,extras)
            if raw_guesses:
                metrics["raw_predictions"] = guesses
            elif not encode:
                metrics["predictions"] = restore_ids(base,guesses,extras)
        if encode:
            return struct.pack("<I",len(catalog)) + catalog + stream.read_bytes()
    return restore_ids(base,variants,extras)
