"""Measure a second zstd pass over complete, previously verified BRIDGE01 archives."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import time
from tempfile import TemporaryDirectory

import zstandard as zstd

from bridge_codec import load_archive, unpack
from bridge_bench import run_codec
from corpus import compare


def test(archive, report, levels, keep=None, source=None):
    data = archive.read_bytes()
    result = json.loads(report.read_text())
    code = result["encode"]
    spec, parts = load_archive(archive)
    check = result["verification"]
    if (code["archive_bytes"] != len(data) or code["spec"] != spec or not check["verified"]
            or code["source_sha256"] != check["sha256"]
            or json.loads(unpack(parts["manifest"]))["sha256"] != check["sha256"]
            or any(code["segments"].get(k) != len(v) for k, v in parts.items())):
        raise ValueError("Use the same verified archive as in the original benchmark")
    digest = sha256(data).hexdigest()
    if code.get("archive_sha256", digest) != digest:
        raise ValueError("Archive no longer matches its recorded digest")
    trials = []
    best = data
    level_used = None
    for level in levels:
        t0 = time.perf_counter()
        packed = zstd.ZstdCompressor(level=level, write_checksum=True).compress(data)
        t1 = time.perf_counter()
        recovered = unpack(packed)
        t2 = time.perf_counter()
        if recovered != data or sha256(recovered).hexdigest() != digest:
            raise ValueError("The outer layer did not preserve the inner archive")
        if len(packed) < len(best):
            best = packed
            level_used = level
        row = dict(level=level, bytes=len(packed), delta=len(packed) - len(data),
                   encode_s=t1-t0, decode_s=t2-t1, verified=True)
        trials.append(row)
        print(json.dumps(dict(name=archive.stem, **row)), flush=True)
    final = archive
    if keep and len(best) < len(data):
        keep.mkdir(exist_ok=True, parents=True)
        final = keep / (archive.name + ".zst")
        if final.is_symlink() or (final.exists() and final.read_bytes()!=best):
            raise FileExistsError(final)
        if not final.exists():
            with final.open("xb") as file:
                file.write(best)
    stats = dict(name=archive.name, source_sha256=check["sha256"], archive_sha256=digest,
                 archive_bytes=len(data), best_bytes=len(best), best_sha256=sha256(best).hexdigest(),
                 level_used=level_used, zstd=list(zstd.ZSTD_VERSION), trials=trials)
    if source:
        with TemporaryDirectory() as tmp:
            output = Path(tmp)/"decoded"
            decoded = run_codec("decode", final, output, "--threads", spec.get("threads",8), "--fast-utf8")
            verification = compare(source,output)
            if verification != check or decoded["sha256"] != check["sha256"]:
                raise ValueError("Full verification of second layer failed")
            stats.update(verification=verification, decode_MB_s=decoded["MB_s"],
                         process_decode_s=decoded["process_seconds"], final=str(final))
    return stats


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archives", type=Path, nargs="+")
    p.add_argument("--reports", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--keep", type=Path, help="save the second layer only if smaller")
    p.add_argument("--source", type=Path, help="also decode the selected archive from scratch and compare")
    p.add_argument("--levels", type=int, nargs="+", default=[3, 19, 22])
    args = p.parse_args()
    reports = [args.reports / (archive.stem + ".json") for archive in args.archives]
    if args.output.suffix != ".json" or args.output.resolve() in {a.resolve() for a in reports+args.archives}:
        p.error("Provide a distinct JSON report for the outer layer")
    if args.source and (not args.keep or any(x.resolve().is_relative_to(args.source.resolve())
                                              for x in (args.keep,args.output))):
        p.error("For --source choose --keep and --output outside the source")
    results = [test(a, r, args.levels, args.keep, args.source)
               for a, r in zip(args.archives, reports, strict=True)]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, ensure_ascii=False, indent=2)+"\n")


if __name__ == "__main__":
    main()
