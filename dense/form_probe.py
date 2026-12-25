"""Check and compare just the spelling stream over an encoder's folded sequence."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import time

import numpy as np

from dense.variants import variant_stream, restore_ids, fold
from tokenizer import frequency_tokens


def probe(data, count, span, memory, rate, split=0, version=None):
    with np.load(data) as d:
        vocab = d["vocab"]
        base = d["base"][:count]
        variants = d["variants"][:count]
        extras = d["extras"]
    kwargs = dict(span=span,rate=rate,split=split,form_version=version or (3 if split else 2))
    parts = {}
    m = {}
    t = time.perf_counter()
    payload = variant_stream(base,vocab,memory,variants=variants.copy(),extras=extras,metrics=m,side=parts,**kwargs)
    begin = time.perf_counter()
    other = {}
    recovered = variant_stream(base,vocab,memory,payload=payload,metrics=other,side=parts,**kwargs)
    guesses = other.pop("predictions")
    if "baseline_predictions" in other:
        before=other.pop("baseline_predictions")
        if np.count_nonzero(before!=recovered)!=m["before_pairs_errors"]:
            raise ValueError("Invalid accuracy before pair flags")
    if (m!=other or np.count_nonzero(guesses!=recovered)!=m["errors"]
            or not np.array_equal(restore_ids(base,variants,extras),recovered)):
        raise ValueError("Incorrect spelling, prediction or metrics")
    side_bytes = len(parts.get("style",b""))
    return dict(span=span,rate=rate,split=split,version=kwargs["form_version"],
                memory=memory,chars=len(base),variants=len(payload),style=side_bytes,
                total=len(payload)+side_bytes,sha256=sha256(recovered).hexdigest(),
                encode_s=begin-t,decode_s=time.perf_counter()-begin,**m)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache",type=Path)
    parser.add_argument("--source",type=Path,help="create a fresh cache from this normalized file")
    parser.add_argument("--span",type=int)
    parser.add_argument("--split",type=int,default=0)
    parser.add_argument("--version",type=int,choices=(2,3,4,5))
    parser.add_argument("--rate",type=int,default=20)
    parser.add_argument("--memory",type=int,default=24)
    parser.add_argument("--count",type=int)
    parser.add_argument("--report",type=Path)
    args = parser.parse_args()
    if args.source:
        args.cache.parent.mkdir(exist_ok=True,parents=True)
        vocab, base, forms, extras = fold(*frequency_tokens(args.source.read_bytes()),"han")
        with args.cache.open("xb") as stream:
            np.savez(stream,vocab=vocab,base=base,variants=forms,extras=extras)
    row = probe(args.cache,args.count,args.span,args.memory,args.rate,args.split,args.version)
    print(json.dumps(row),flush=True)
    if args.report:
        args.report.parent.mkdir(exist_ok=True,parents=True)
        with args.report.open("x") as out:
            out.write(json.dumps(row,indent=2)+"\n")


if __name__=="__main__":
    main()
