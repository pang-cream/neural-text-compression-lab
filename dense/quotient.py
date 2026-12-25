"""Estimate the quotient of each character ID after decoding its low bits.

All low bits are known. The only high bits available to the predictor are
those already recovered in reading order. No pretrained weights are loaded.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import time

import numpy as np

from dense.variants import variant_stream
from tokenizer import frequency_tokens


def catalog(size, bits):
    count=1<<bits
    if not (8<=bits<=13 and count<size<=65535):
        raise ValueError("Quotient coding needs a nontrivial 8..13-bit remainder")
    extra=((size-1-np.arange(count))>>bits).astype("u1")
    lookup=np.arange(size,dtype="<u2")
    lookup[count:]=lookup[count:][np.argsort(lookup[count:]%count,kind="stable")]
    return extra,lookup


def arithmetic(vocab, hints, bits, *, ids=None, blob=None, memory=23, rate=5):
    if (ids is None)==(blob is None):
        raise ValueError("Expected either complete character IDs or a quotient stream")
    if int(hints.max()) >= (1<<bits):
        raise ValueError("Out-of-range remainder")
    extra, lookup=catalog(len(vocab),bits)
    meta={}
    kwargs=dict(span=0,rate=rate,memory=memory,metrics=meta,raw_guesses=True)
    if ids is not None:
        if not np.array_equal(ids&((1<<bits)-1),hints) or ids.max()>=len(vocab):
            raise ValueError("Wrong character IDs for quotient coding")
        blob=variant_stream(hints,vocab[lookup],variants=(ids>>bits).astype("u1"),extras=extra,**kwargs)
        restored=None
    else:
        idx=variant_stream(hints,vocab[lookup],payload=blob,**kwargs)
        restored=lookup[idx]
        if not np.array_equal(restored&((1<<bits)-1),hints):
            raise ValueError("Incorrect quotient stream layout")
    predicted=hints | (meta["raw_predictions"].astype("<u2")<<bits)
    if np.any(predicted>=len(vocab)):
        raise ValueError("Predicted quotient outside the vocabulary")
    return blob,predicted,restored


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("source",type=Path)
    p.add_argument("report",type=Path)
    p.add_argument("--count",type=int)
    p.add_argument("--bits",type=int,default=11)
    p.add_argument("--memory",type=int,default=23)
    p.add_argument("--rate",type=int,default=5)
    args=p.parse_args()
    raw=args.source.read_bytes()
    vocab, ids=frequency_tokens(raw)
    ids=ids[:args.count]
    hints=ids&((1<<args.bits)-1)
    kw=dict(memory=args.memory,rate=args.rate)
    start=time.perf_counter()
    stream,y,_=arithmetic(vocab,hints,args.bits,ids=ids,**kw)
    t=time.perf_counter()
    _,z,x=arithmetic(vocab,hints,args.bits,blob=stream,**kw)
    elapsed=time.perf_counter()-t
    if not np.array_equal(y,z) or not np.array_equal(ids,x):
        raise ValueError("Quotient predictions or IDs failed verification")
    body=vocab[ids]!=30
    data=dict(bits=args.bits,rate=args.rate,memory=args.memory,count=len(ids),
              encode_s=t-start,decode_s=elapsed,quotient_B=len(stream),
              prior=float(np.mean(ids==hints)),accuracy=float(np.mean(ids==y)),
              body_accuracy=float(np.mean(ids[body]==y[body])),
              prediction_sha256=sha256(z).hexdigest(),id_sha256=sha256(ids).hexdigest(),
              source_sha256=sha256(raw).hexdigest())
    args.report.parent.mkdir(parents=True,exist_ok=True)
    with args.report.open("x") as f:
        json.dump(data,f,indent=2)
    print(json.dumps(data))


if __name__=="__main__":
    main()
