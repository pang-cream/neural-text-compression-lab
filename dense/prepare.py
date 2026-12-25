"""Build encoder-only probability traces for delayed integration of an online context mixer.

Only the final .brg file is delivered. None of the trace, the uncompressed
input, the encoder's directory or the previous model state is used to decode.
"""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import subprocess
import time

import numpy as np

from corpus import tokenize
from dense.ordering import arrange, make_index
from dense.tokens import prefix_encode, prefix_decode, undo_lanes
from dense.tree import POLICIES
from tokenizer import frequency_tokens
from online_payload import NNCP, PROFILES, ROOT, _monitor, binary_signature, command


def run_backend(content, action, program, work, log, report, options=(), extra=None, progress=None):
    env = dict(os.environ, CUBLAS_WORKSPACE_CONFIG=":4096:8")
    env.pop("BRG_TRACE", None)
    env.pop("BRG_PREDICTIONS", None)
    env["LD_LIBRARY_PATH"] = os.pathsep.join(
        item for item in (str(NNCP), "/usr/local/cuda/lib64", env.get("LD_LIBRARY_PATH")) if item)
    if extra:
        env.update(extra)
    source, dest = work / "input.bin", work / "output.bin"
    source.write_bytes(content)
    cmd = [str(NNCP / program), "--cuda", *options, action, str(source), str(dest)]
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("wb") as out:
        with subprocess.Popen(cmd, cwd=work, env=env, stdout=out, stderr=out) as child:
            _monitor(child, report, progress)
    if child.returncode:
        raise RuntimeError(f"NNCP exited with code {child.returncode}. Check {log}")
    text = log.read_text()
    params = re.search(r"online_parameters=(\d+)", text)
    hits = re.search(r"online_hits=(\d+) online_symbols=(\d+)", text)
    report.update(online_params=int(params[1]), online_hits=int(hits[1]), online_tokens=int(hits[2]),
                  online_log=log.name, online_acc=int(hits[1]) / int(hits[2]))
    source.unlink()
    return dest


def inspect(work, meta):
    depth = meta["symbols"].bit_length()-1
    n = meta["online_tokens"]
    header = np.fromfile(work / "trace.bin", dtype="<u4", count=3)
    if (len(header) != 3 or header[0] != 0x31435254 or header[2] != meta["symbols"]
            or (work / "trace.bin").stat().st_size != 12 + n * 2 * (depth+2)):
        raise ValueError("Broken probability trace")
    entries = np.memmap(work / "trace.bin", dtype="<u2", mode="r", offset=12, shape=(n, depth+2))
    ids = undo_lanes(entries[:, 0], PROFILES[meta["profile"]][2])
    if sha256(ids.astype(">u2")).hexdigest() != meta["symbol_sha256"]:
        raise ValueError("Incorrect interleaving order")
    return int(header[1])


def prepare(args):
    work = args.directory.resolve()
    if (work.is_relative_to(args.source.resolve()) or
            (args.originals and work.is_relative_to(args.originals.resolve()))):
        raise ValueError("Use a scratch directory outside the source")
    work.mkdir(parents=True, exist_ok=False)
    t0 = time.perf_counter()
    started_at = time.time()
    manifest, raw = tokenize(args.source)
    vocab, ids = frequency_tokens(raw)
    if len(vocab) > 65535:
        raise ValueError("Use at most 65535 unique characters")
    extras = None
    if args.fold:
        from dense.variants import fold
        vocab, ids, forms, extras = fold(vocab, ids, args.fold)
        del forms
    if args.order_policy and not args.phrases:
        from dense.permutation import permute
        vocab, ids, extras = permute(vocab, ids, args.symbols, args.order_policy, extras)
    order = make_index(ids, raw, args.originals) if args.originals else b""
    transformed = arrange(ids, order)
    if args.reverse:
        transformed = transformed[::-1]
    if args.phrases:
        from dense.phrases import learn, expand
        n = len(extras) if extras is not None else len(vocab)
        words, rules = learn(transformed,n,args.phrases,args.symbols,args.phrase_score,
                             args.order_policy=="cluster")
        if not np.array_equal(expand(words,rules,len(ids)),transformed):
            raise ValueError("Non-reversible phrase dictionary")
        transformed = words
        (work / "phrases.bin").write_bytes(rules)
    coded = prefix_encode(transformed, args.symbols)
    if not np.array_equal(prefix_decode(coded, args.symbols), transformed):
        raise ValueError("Tokenizer did not roundtrip")
    (work / "order.bin").write_bytes(order)
    data = coded.astype(">u2").tobytes()
    log = ROOT / "work" / "logs" / "benchmark" / "dense" / (work.name + "-trace.log")
    params = command(args.profile, args.symbols)
    sig = binary_signature("nncp_trace")
    meta = dict(source_sha256=manifest["sha256"], source_bytes=len(raw), tokens=len(ids),
                started_at=started_at,
                profile=args.profile, symbols=args.symbols, sorted=bool(order), signature=sig, fold=args.fold,
                order_policy=args.order_policy, reverse=args.reverse,
                phrases=args.phrases, phrase_score=args.phrase_score,
                symbol_sha256=sha256(data).hexdigest(), online_tokens=len(coded),
                options=params, prepare_seconds=time.perf_counter()-t0)
    print(json.dumps(meta), flush=True)
    (work / "config.json").write_text(json.dumps(meta, indent=2)+"\n")
    from dense.progress import Progress
    progress = Progress(args.publish, work.name, log, meta, work)
    start = time.perf_counter()
    output = run_backend(data, "c", "nncp_trace", work, log, meta, params,
                         {"BRG_TRACE": str(work / "trace.bin")}, progress)
    meta["online_seconds"] = time.perf_counter()-start
    meta["header"] = inspect(work, meta)
    meta["ordinary_bytes"] = output.stat().st_size
    meta["stream_sha256"] = sha256(output.read_bytes()).hexdigest()
    meta["seconds"] = time.perf_counter()-t0
    (work / "complete.json").write_text(json.dumps(meta, indent=2)+"\n")
    print(json.dumps(meta), flush=True)
    progress.finish()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("directory", type=Path, help="new scratch directory for encoder-only intermediates")
    parser.add_argument("--originals", type=Path, help="optional original directory giving article boundaries")
    parser.add_argument("--symbols", type=int, default=4096)
    parser.add_argument("--fold", choices=("han","case"))
    parser.add_argument("--order-policy", choices=("cluster","bands","unicode","script",*POLICIES))
    parser.add_argument("--reverse", action="store_true")
    parser.add_argument("--phrases", type=int, default=0)
    parser.add_argument("--phrase-score", choices=("pmi","count"),default="pmi")
    parser.add_argument("--profile", choices=PROFILES, default="replay12")
    parser.add_argument("--publish", action="store_true")
    args = parser.parse_args()
    if args.symbols not in (512,1024,2048,4096,8192):
        parser.error("Choose a power of two between 512 and 8192")
    if args.phrases and (not 1 <= args.phrases <= 8192 or args.reverse
                         or args.order_policy not in (None,"cluster")):
        parser.error("Phrase coding uses forward order and optional cluster ordering")
    prepare(args)


if __name__ == "__main__":
    main()
