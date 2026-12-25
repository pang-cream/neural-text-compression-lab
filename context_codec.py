"""Archive Unicode anchors and edits and validate exact recovery in a new process."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import NamedTemporaryFile, TemporaryDirectory
import time

import numpy as np
import torch
import zstandard as zstd

from codec import HEADER, header_bytes, restore
from context_model import block_count, column_count, corpus_tokens, indices, make_model, token_dtype
from corpus import compare, tokenize
from inference_report import html_table
from model import DTYPES, configure, peak_mib, runtime_signature, synchronize
from tokenizer import decode_codepoints
from character_samples import edits_for_sample, sample_text

MAGIC = b"BLCTX001"
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")


def build_model(spec, options, device):
    configure(device, options["threads"], deterministic=True)
    return make_model(spec).eval().to(dtype=DTYPES[options["dtype"]])


def weight_data(net):
    return b"".join(p.detach().contiguous().view(torch.uint8).numpy().tobytes()
                    for p in net.parameters())


def read_weights(net, packed, dtype):
    values = torch.frombuffer(bytearray(packed), dtype=dtype)
    if values.numel() != sum(p.numel() for p in net.parameters()):
        raise ValueError("Unexpected model weight count")
    offset = 0
    with torch.no_grad():
        for param in net.parameters():
            end = offset + param.numel()
            param.copy_(values[offset:end].reshape(param.shape))
            offset = end


def prepare_inference(net, anchors, spec, options, size, device):
    block, symbols = spec["block"], spec["symbols"]
    anchor_count = net.anchor_pos.numel()
    blocks = block_count(size, block)
    inputs = torch.full((blocks * anchor_count,), symbols, dtype=torch.int64, device=device)
    inputs[:anchors.size] = torch.from_numpy(anchors.astype(np.int64)).to(device)
    net.to(device)
    if getattr(net, "lstm", None) is not None:
        net.lstm.flatten_parameters()
    return inputs.view(blocks, anchor_count), torch.arange(options["batch"], device=device)


def infer(net, anchors, spec, options, size, device):
    block = spec["block"]
    hole_count = net.hole_pos.numel()
    holes = column_count(size, block, indices(block, spec["stride"])[1])
    batch = options["batch"]
    with torch.inference_mode():
        inputs, rows = prepare_inference(net, anchors, spec, options, size, device)
        results = torch.empty(holes, dtype=torch.int32, device=device)
        synchronize(device)
        start = time.perf_counter()
        for first in range(0, len(inputs), batch):
            ids = (rows + first).clamp_max(len(inputs) - 1)
            guess = net.predict_scores(net(inputs[ids], ids), options["confidence"]).T.reshape(-1)
            offset = first * hole_count
            count = min(guess.numel(), holes - offset)
            results[offset:offset + count] = guess[:count]
        output = results.cpu().numpy()
    return output, time.perf_counter() - start


def split_tokens(tokens, spec):
    block = spec["block"]
    anchors, holes = indices(block, spec["stride"])
    padded = np.zeros(block_count(tokens.size, block) * block, dtype=tokens.dtype)
    padded[:tokens.size] = tokens
    matrix = padded.reshape(-1, block)
    return (matrix[:, anchors].reshape(-1)[:column_count(tokens.size, block, anchors)],
            matrix[:, holes].reshape(-1)[:column_count(tokens.size, block, holes)])


def join_tokens(anchors, holes, spec, size):
    block = spec["block"]
    a_pos, h_pos = indices(block, spec["stride"])
    matrix = np.empty((block_count(size, block), block), dtype=holes.dtype)
    full, tail = divmod(size, block)
    matrix[:full, a_pos] = anchors[:full * a_pos.size].reshape(full, a_pos.size)
    matrix[:full, h_pos] = holes[:full * h_pos.size].reshape(full, h_pos.size)
    if tail:
        matrix[-1, a_pos[a_pos < tail]] = anchors[full * a_pos.size:]
        matrix[-1, h_pos[h_pos < tail]] = holes[full * h_pos.size:]
    return matrix.reshape(-1)[:size]


def corrections(predicted, target, symbols):
    missing = predicted == symbols
    wrong = predicted != target
    mask = np.packbits(wrong[~missing], bitorder="little").tobytes()
    return mask + target[wrong].tobytes(), dict(
        missing_chars=int(np.count_nonzero(missing)),
        substituted_chars=int(np.count_nonzero(wrong & ~missing)),
        matched_masked_chars=int(np.count_nonzero(~wrong)))


def fix_tokens(predicted, edit_bytes, symbols):
    gaps = predicted == symbols
    present = np.flatnonzero(~gaps)
    mask_length = (present.size + 7) // 8
    if len(edit_bytes) < mask_length:
        raise ValueError("Correction bitmap is truncated")
    mask = np.unpackbits(np.frombuffer(edit_bytes[:mask_length], dtype=np.uint8),
                         bitorder="little", count=present.size)
    changes = gaps.copy()
    changes[present] = mask
    values = np.frombuffer(edit_bytes[mask_length:], dtype=token_dtype(symbols))
    if values.size != np.count_nonzero(changes) or np.any(values >= symbols):
        raise ValueError("Invalid character IDs in correction stream")
    fixed = predicted.astype(token_dtype(symbols))
    fixed[changes] = values
    return fixed


def encode(args):
    started = time.perf_counter()
    manifest, _, alphabet, tokens = corpus_tokens(args.source)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    spec = checkpoint["spec"]
    if checkpoint["source_sha256"] != manifest["sha256"] or spec["symbols"] != alphabet.size:
        raise ValueError("Checkpoint was trained on a different corpus")
    device = torch.device("cuda", 0) if args.device == "cuda" else torch.device("cpu")
    options = dict(dtype=args.dtype, batch=args.batch, threads=args.threads, confidence=args.confidence)
    net = build_model(spec, options, device)
    net.load_state_dict(checkpoint["state"])
    packed_weights = weight_data(net)
    anchors, actual = split_tokens(tokens, spec)
    predicted, inference_seconds = infer(net, anchors, spec, options, tokens.size, device)
    edits, counts = corrections(predicted, actual, spec["symbols"])
    compressor = zstd.ZstdCompressor(level=3, write_checksum=True)
    packed_anchors = compressor.compress(anchors)
    packed_edits = compressor.compress(edits)
    pieces = (alphabet.tobytes(), packed_weights, packed_anchors, packed_edits)
    meta = dict(manifest, spec=spec, options=options, tokens=int(tokens.size),
                runtime=runtime_signature(device, options["threads"]), segments=[len(v) for v in pieces])
    payload = json.dumps(meta, ensure_ascii=False, separators=(",", ":")).encode()
    header = HEADER.pack(MAGIC, len(payload)) + payload
    args.archive.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=args.archive.parent, delete=False) as file:
        temporary = Path(file.name)
        try:
            file.write(header)
            for p in pieces:
                file.write(p)
            file.close()
            temporary.replace(args.archive)
        finally:
            temporary.unlink(missing_ok=True)
    return dict(source_bytes=meta["bytes"], source_tokens=meta["tokens"],
                archive_bytes=args.archive.stat().st_size, weight_bytes=len(packed_weights),
                vocabulary_bytes=len(pieces[0]), anchor_bytes=len(packed_anchors),
                correction_bytes=len(packed_edits), metadata_bytes=len(header),
                anchor_count=int(anchors.size), masked_count=int(actual.size),
                **counts, encode_MB_s=meta["bytes"] / (time.perf_counter() - started) / 1e6,
                inference_MB_s=meta["bytes"] / inference_seconds / 1e6, peak_gpu_MiB=peak_mib(device))


def read_archive(path):
    with path.open("rb") as file:
        magic, length = HEADER.unpack(file.read(HEADER.size))
        if magic != MAGIC or length > path.stat().st_size - HEADER.size:
            raise ValueError("Invalid contextual archive")
        meta = json.loads(file.read(length))
        pieces = tuple(file.read(count) for count in meta["segments"])
        if [len(p) for p in pieces] != meta["segments"] or file.read(1):
            raise ValueError("Invalid contextual archive segment sizes")
    return meta, pieces


def decode(args):
    started = time.perf_counter()
    meta, (vocab, weights, visible, edits) = read_archive(args.archive)
    spec, options, size = meta["spec"], meta["options"], meta["tokens"]
    symbols = spec["symbols"]
    device = torch.device("cuda", 0) if args.device == "cuda" else torch.device("cpu")
    net = build_model(spec, options, device)
    if runtime_signature(device, options["threads"]) != meta["runtime"]:
        raise ValueError("Decoder runtime does not match the recorded inference runtime")
    read_weights(net, weights, DTYPES[options["dtype"]])
    alphabet = np.frombuffer(vocab, dtype="<u4")
    decompressor = zstd.ZstdDecompressor()
    anchors = np.frombuffer(decompressor.decompress(visible, allow_extra_data=False),
                            dtype=token_dtype(symbols))
    expected = column_count(size, spec["block"], indices(spec["block"], spec["stride"])[0])
    if alphabet.size != symbols or anchors.size != expected or np.any(anchors >= symbols):
        raise ValueError("Invalid vocabulary or anchor stream")
    predicted, seconds = infer(net, anchors, spec, options, size, device)
    fixed = fix_tokens(predicted, decompressor.decompress(edits, allow_extra_data=False), symbols)
    tokens = join_tokens(anchors, fixed, spec, size)
    raw = decode_codepoints(alphabet, tokens)
    restore(meta, memoryview(raw), args.output)
    elapsed = time.perf_counter() - started
    result = dict(sha256=meta["sha256"], decoded_bytes=len(raw), decode_MB_s=len(raw) / elapsed / 1e6,
                  inference_MB_s=len(raw) / seconds / 1e6, peak_gpu_MiB=peak_mib(device))
    if args.samples:
        view = np.where(predicted == symbols, -1, predicted)
        result["samples"] = sample_text(alphabet, tokens, join_tokens(anchors, view, spec, size),
                                        args.samples)
    return result


def fresh(*args):
    return json.loads(subprocess.check_output([sys.executable, __file__, *map(str, args)], text=True))


def comparison_html(result):
    rows = []
    for row in result["samples"]:
        difference = (f"对齐后漏 {row['aligned_missing']} · 多 {row['aligned_inserted']} · "
                      f"错 {row['aligned_substituted']}")
        rows.append([row["token_offset"], row["original"], row["predicted"], row["restored"], difference])
    table = html_table(("全局字符位置", "原文", "模型原始预测（可漏字）", "补全后恢复", "预测差异"), rows)
    return ("<!doctype html><meta charset='utf-8'><title>漏字与恢复对照</title>"
            "<style>body{font:14px system-ui;margin:16px}table{border-collapse:collapse;width:100%;"
            "table-layout:fixed}th,td{padding:8px;vertical-align:top;border-bottom:1px solid #ccc;"
            "white-space:pre-wrap;overflow-wrap:anywhere}th{background:#edf1f7}</style>"
            "<h2>原文、可漏字预测与无损恢复</h2><p>预测按字符对齐，恢复结果已通过逐字节校验。</p>"
            + table)


def benchmark(args):
    with TemporaryDirectory() as directory:
        root = Path(directory)
        archive = root / "corpus.blctx"
        output = root / "restored"
        packed = fresh("encode", args.source, args.checkpoint, archive, "--device", args.device,
                       "--dtype", args.dtype, "--batch", args.batch, "--threads", args.threads,
                       "--confidence", args.confidence)
        recovered = fresh("decode", archive, output, "--device", args.device, "--samples", args.samples)
        equality = compare(args.source, output)
    meta, raw = tokenize(args.source)
    if equality["sha256"] != recovered["sha256"] or equality["sha256"] != meta["sha256"]:
        raise ValueError("Byte comparison differs from decoder SHA-256")
    text = raw.decode("utf-8", "surrogateescape")
    for row in recovered.get("samples", []):
        start = row["token_offset"]
        original = text[start:start + row["size"]]
        row["original"] = original.encode("utf-32-le", "surrogatepass").decode("utf-32-le", "replace")
    zstd_payload = zstd.ZstdCompressor(level=3, write_checksum=True).compress(raw)
    base_header = header_bytes(dict(meta, mode="zstd", weight_bytes=0))
    result = dict(encode=packed, decode=recovered, verification=equality,
                  zstd_archive_bytes=len(base_header) + len(zstd_payload))
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    args.report.with_suffix(".html").write_text(
        comparison_html(recovered) if "samples" in recovered else "<!doctype html><title>Verified</title>",
        encoding="utf-8")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    pack = sub.add_parser("encode")
    pack.add_argument("source", type=Path)
    pack.add_argument("checkpoint", type=Path)
    pack.add_argument("archive", type=Path)
    unpack = sub.add_parser("decode")
    unpack.add_argument("archive", type=Path)
    unpack.add_argument("output", type=Path)
    bench = sub.add_parser("bench")
    bench.add_argument("source", type=Path)
    bench.add_argument("checkpoint", type=Path)
    bench.add_argument("report", type=Path)
    for child in (pack, unpack, bench):
        child.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    for child in (pack, bench):
        child.add_argument("--dtype", choices=DTYPES, default="fp16")
        child.add_argument("--batch", type=int, default=512)
        child.add_argument("--threads", type=int, default=4)
        child.add_argument("--confidence", type=float, default=0.10)
    for child in (unpack, bench):
        child.add_argument("--samples", type=int, default=6)
    args = parser.parse_args()
    if args.command != "decode" and (min(args.batch, args.threads) < 1 or not 0 <= args.confidence <= 1):
        parser.error("batch and threads must be positive and confidence must fall in [0, 1]")
    if args.command != "encode" and args.samples < 0:
        parser.error("samples must be nonnegative")
    if args.command == "encode" and args.archive.resolve().is_relative_to(args.source.resolve()):
        parser.error("write the archive outside the corpus")
    result = {"encode": encode, "decode": decode, "bench": benchmark}[args.command](args)
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
