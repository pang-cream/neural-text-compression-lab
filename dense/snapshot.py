"""Optional, write-only research snapshots of the three online Transformers.

No ML framework is required in an independent decoder. Shape/byte checks are
made both before and after streaming the raw little-endian LibNC coefficients.
Use safetensors.safe_open separately to inspect the resulting snapshots.
"""
from collections import Counter
from hashlib import sha256
import json
from math import prod
from pathlib import Path
import shutil
import struct
import sys

import numpy as np


def digest(path, skip=0):
    result = sha256()
    with path.open("rb") as stream:
        stream.seek(skip)
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            result.update(chunk)
    return result.hexdigest()


def convert(folder, target, expected, metadata):
    if sys.byteorder != "little":
        raise ValueError("This LibNC exporter requires little-endian data")
    header = {"__metadata__": metadata}
    counts = Counter()
    raw = folder / "final-weights.bin"
    offset = 0
    for row in (folder / "final-weights.tsv").read_text().splitlines():
        name, dtype, *dims = row.split("\t")
        shape = list(map(int, dims))
        if not name or name in header or any(i <= 0 for i in shape):
            raise ValueError("Invalid or duplicate parameter name or shape")
        n = prod(shape)
        end = offset + {"F16": 2, "BF16": 2, "F32": 4}[dtype] * n
        header[name] = dict(dtype=dtype, shape=shape, data_offsets=[offset, end])
        counts[dtype] += n
        offset = end
    if expected < 1 or sum(counts.values()) != expected or raw.stat().st_size != offset:
        raise ValueError(f"Wrong coefficient count or length: {counts}, expected {expected}")
    encoded = json.dumps(header, ensure_ascii=False, separators=(",", ":")).encode()
    encoded += b" " * (-len(encoded) % 8)
    with target.open("xb") as dst, raw.open("rb") as src:
        dst.write(struct.pack("<Q", len(encoded)))
        dst.write(encoded)
        shutil.copyfileobj(src, dst, 1 << 20)
    raw_sha = digest(raw)
    skip = 8 + len(encoded)
    if target.stat().st_size != offset + skip or digest(target, skip) != raw_sha:
        raise ValueError("Exported tensors differ from LibNC buffers")
    return dict(file=target.name, sha256=digest(target), raw_sha256=raw_sha,
                parameters=expected, by_dtype=dict(counts), tensors=len(header)-1,
                bytes=target.stat().st_size)


def export(target, archive, folder, report, spec, parts, mapping, other_sha):
    from dense.compact import vocab_array
    from online_payload import command

    target = Path(target)
    target.mkdir(parents=True, exist_ok=False)
    info = spec["adaptive"]
    symbols = len(mapping)
    ref = dict(archive_sha256=digest(archive), target_sha256=report["sha256"],
               source="NNCP 2024-06-05 / LibNC", order="C; reversed LibNC axes",
               scope="final parameter tensors only; no optimizer, cache or mixer state")
    records = []
    models = (info, info["peer"], info["stack"])
    vocab = vocab_array(spec, parts)[:spec.get("bases", spec["symbols"])]
    with (target / "base-vocabulary.tsv").open("x", encoding="utf-8") as stream:
        stream.write("primary_id\talternate_id\tcodepoint\n")
        for i, cp in enumerate(vocab):
            alt = int(mapping[i]) if i < symbols - 64 else i
            stream.write(f"{i}\t{alt}\tU+{cp:04X}\n")
    for i, (model, stats) in enumerate(zip(models, report["online_models"], strict=True)):
        profile = model["profile"]
        metadata = dict(ref, profile=profile, gpu=str(model.get("gpu", info["signature"]["gpu"])),
                        vocabulary="primary" if i < 2 else "alternate",
                        symbols_sha256=info["symbol_sha256"] if i < 2 else other_sha)
        target_file = target / f"{i+1}-{profile}.safetensors"
        record = convert(folder / f"gpu{i}", target_file, stats["params"], metadata)
        records.append(dict(record, **metadata, options=command(profile, symbols), hits=stats["hits"]))
    vocab_file = target / "base-vocabulary.tsv"
    payload = dict(**ref, models=records, symbols=info["count"], alphabet=symbols,
                   base_vocabulary_sha256=digest(vocab_file), runtime=info["signature"])
    (target / "snapshot.json").write_text(json.dumps(payload, indent=2) + "\n")
    report["snapshots"] = records


def collect(target, archive, folder, report, spec, parts, mapping, other_sha):
    """Keep the actual decode verifiable even when an optional export fails."""
    try:
        export(target, archive, folder, report, spec, parts, mapping, other_sha)
    except (OSError, KeyError, ValueError) as exc:
        report["snapshot_error"] = str(exc)
        print(f"Optional coefficient export failed: {exc}", file=sys.stderr)
        # Leave recoverable raw arrays next to an incomplete export, never
        # inside the archive. The partial directory is clearly labelled.
        try:
            partial = Path(target) / "incomplete"
            partial.mkdir(parents=True, exist_ok=False)
            for path in folder.glob("gpu*/final-weights.*"):
                shutil.move(path, partial / f"{path.parent.name}-{path.name}")
        except OSError as error:
            print(f"Cannot retain partial coefficients: {error}", file=sys.stderr)
