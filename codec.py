"""Encode, decode and compare byte-exact BLSTM archives."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path, PurePosixPath
import struct
import sys
from tempfile import NamedTemporaryFile, TemporaryDirectory
import time

import numpy as np
import zstandard as zstd

from corpus import compare, tokenize, validate_path

MAGIC = b"BLSTM001"
HEADER = struct.Struct("<8sQ")
DTYPE_NAMES = ("fp32", "fp16", "bf16", "w8a16")
MODES = ("weights", "xor", "zstd")
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")


class Predictions:
    def __init__(self, spec, options, device):
        if sys.byteorder != "little":
            raise RuntimeError("Version 1 requires a little-endian host")
        import torch
        from model import ByteLSTM, DTYPES, configure, runtime_signature

        self.torch = torch
        self.device = torch.device("cuda", 0) if device == "cuda" else torch.device("cpu")
        self.quantized = options["dtype"] == "w8a16"
        self.dtype = DTYPES["fp16" if self.quantized else options["dtype"]]
        self.options = options
        self.spec = spec
        configure(self.device, options["threads"], deterministic=True)
        self.runtime = runtime_signature(self.device, options["threads"])
        self.net = ByteLSTM(**spec).to(dtype=self.dtype).eval()
        self.param_count = sum(p.numel() for p in self.net.parameters())
        if self.quantized:
            scale_count = sum(self.weight_rows(p) for p in self.net.parameters())
            self.weight_bytes = self.param_count + 4 * scale_count
        else:
            self.weight_bytes = self.param_count * self.net.position.element_size()

    @staticmethod
    def weight_rows(param):
        return param.shape[0] if param.ndim == 2 else 1

    def pack_weights(self, state):
        torch = self.torch
        if not self.quantized:
            self.net.load_state_dict(state)
            return b"".join(p.detach().contiguous().view(torch.uint8).numpy().tobytes()
                            for p in self.net.parameters())
        pieces = []
        for name, param in self.net.named_parameters():
            values = state[name].detach().float().reshape(self.weight_rows(param), -1)
            scale = values.abs().amax(dim=1, keepdim=True) / 127
            scale.masked_fill_(scale == 0, 1)
            codes = (values / scale).round().clamp(-127, 127).to(torch.int8)
            pieces.extend((scale.numpy().tobytes(), codes.numpy().tobytes()))
        weights = b"".join(pieces)
        self.load(weights)
        return weights

    def to_device(self):
        self.net.to(self.device)
        self.net.lstm.flatten_parameters()

    def device_batches(self, size, limit=None, start_batch=0):
        batch, block = self.options["batch"], self.spec["block"]
        blocks = (size + block - 1) // block
        if blocks != self.spec["blocks"]:
            raise ValueError("Invalid block count for source length")
        torch = self.torch
        indexes = torch.arange(batch, device=self.device)
        with torch.inference_mode():
            stop = blocks if limit is None else min(blocks, batch * (start_batch + limit))
            for first in range(start_batch * batch, stop, batch):
                # Always use the recorded batch shape, including the final partial batch.
                ids = (indexes + first).clamp_max(blocks - 1)
                offset = first * block
                count = min(batch * block, size - offset)
                yield offset, self.net.predict(ids).view(-1)[:count]

    def batches(self, size):
        for offset, guess in self.device_batches(size):
            yield offset, guess.cpu().numpy()

    def load(self, data):
        if len(data) != self.weight_bytes:
            raise ValueError("Unexpected serialized weight size")
        torch = self.torch
        buffer = bytearray(data)
        with torch.no_grad():
            values = None if self.quantized else torch.frombuffer(buffer, dtype=self.dtype)
            offset = 0
            for param in self.net.parameters():
                count = param.numel()
                if self.quantized:
                    rows = self.weight_rows(param)
                    scale = torch.frombuffer(buffer, dtype=torch.float32, count=rows, offset=offset)
                    offset += 4 * rows
                    codes = torch.frombuffer(buffer, dtype=torch.int8, count=count, offset=offset)
                    tensor = codes.reshape(rows, -1).float() * scale[:, None]
                else:
                    tensor = values[offset:offset + count]
                param.copy_(tensor.reshape(param.shape))
                offset += count

    def peak(self):
        from model import peak_mib
        return peak_mib(self.device)


def header_bytes(meta):
    text = json.dumps(meta, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return HEADER.pack(MAGIC, len(text)) + text


def pack(args):
    if args.mode != "zstd":
        import torch

    start = time.perf_counter()
    if args.archive.resolve().is_relative_to(args.source.resolve()):
        raise ValueError("Write the archive outside the input")
    meta, source = tokenize(args.source)
    data = np.frombuffer(source, dtype=np.uint8)
    meta.update(mode=args.mode, weight_bytes=0)
    pred, weights, errors = None, b"", None
    predict_seconds = 0.0
    if args.mode != "zstd":
        if args.checkpoint is None or args.batch < 1 or args.threads < 1:
            raise ValueError("Neural mode requires a checkpoint and positive batch and threads")
        checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
        if checkpoint["source_sha256"] != meta["sha256"]:
            raise ValueError("Checkpoint was trained on a different byte stream")
        options = dict(dtype=args.dtype, batch=args.batch, threads=args.threads)
        pred = Predictions(checkpoint["spec"], options, args.device)
        weights = pred.pack_weights(checkpoint["state"])
        meta.update(spec=pred.spec, options=options, runtime=pred.runtime,
                    weight_bytes=len(weights))
        pred.to_device()
        residual = np.empty_like(data)
        errors = 0
        inference_start = time.perf_counter()
        for offset, guess in pred.batches(len(data)):
            actual = data[offset:offset + guess.size]
            delta = residual[offset:offset + guess.size]
            np.bitwise_xor(actual, guess, out=delta)
            errors += int(np.count_nonzero(delta))
        predict_seconds = time.perf_counter() - inference_start
        data = residual
    header = header_bytes(meta)
    byte_acc = (1 - errors / len(source)) if errors is not None and source else None
    if args.mode == "weights" and errors:
        return dict(mode=args.mode, source_bytes=len(source), params=pred.param_count,
                    weight_bytes=len(weights), weights_only_bytes=len(header) + len(weights),
                    wrong_bytes=errors, byte_acc=byte_acc, packed=False)

    payload = b""
    compress_start = time.perf_counter()
    if args.mode != "weights":
        payload = zstd.ZstdCompressor(level=args.level, write_checksum=True).compress(data)
    zstd_seconds = time.perf_counter() - compress_start
    args.archive.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=args.archive.parent, delete=False) as target:
        temp = Path(target.name)
    try:
        with temp.open("wb") as target:
            target.write(header)
            target.write(weights)
            target.write(payload)
        temp.replace(args.archive)
    finally:
        temp.unlink(missing_ok=True)
    seconds = time.perf_counter() - start
    archive_bytes = args.archive.stat().st_size
    return dict(mode=args.mode, source_bytes=len(source), archive_bytes=archive_bytes,
                params=pred.param_count if pred else 0, weight_bytes=len(weights),
                metadata_bytes=len(header), payload_bytes=len(payload), wrong_bytes=errors,
                byte_acc=byte_acc,
                ratio=archive_bytes / len(source) if source else None,
                weights_only_bytes=len(header_bytes(dict(meta, mode="weights"))) + len(weights)
                if pred else None, encode_seconds=seconds, encode_MB_s=len(source) / seconds / 1e6,
                encode_peak_gpu_MiB=pred.peak() if pred else None, packed=True,
                predict_seconds=predict_seconds, zstd_seconds=zstd_seconds)


def read_archive(path):
    with path.open("rb") as source:
        magic, size = HEADER.unpack(source.read(HEADER.size))
        if magic != MAGIC or size > path.stat().st_size - HEADER.size:
            raise ValueError("Invalid BLSTM archive header")
        meta = json.loads(source.read(size))
        if meta["mode"] not in MODES or min(meta["bytes"], meta["weight_bytes"]) < 0:
            raise ValueError("Invalid archive metadata")
        weights = source.read(meta["weight_bytes"])
        if len(weights) != meta["weight_bytes"]:
            raise ValueError("Truncated weights")
        return meta, weights, source.read()


def load_predictor(meta, weights, device):
    pred = Predictions(meta["spec"], meta["options"], device)
    if pred.runtime != meta["runtime"]:
        raise ValueError(f"Archive inference runtime {meta['runtime']} differs from {pred.runtime}")
    pred.load(weights)
    pred.to_device()
    return pred


def previews(args):
    meta, weights, _ = read_archive(args.archive)
    if meta["mode"] == "zstd":
        raise ValueError("zstd archives have no model predictions")
    pred = load_predictor(meta, weights, args.device)
    entries = {entry["path"]: entry for entry in meta["files"]}
    batch_bytes = pred.spec["block"] * pred.options["batch"]
    results = []
    for request in json.loads(args.requests.read_text(encoding="utf-8")):
        entry = entries[request["path"]]
        offset, length = request["offset"], request["length"]
        if length < 1 or not 0 <= offset <= entry["length"] - length:
            raise ValueError(f"Preview is outside file {request['path']}")
        start = entry["offset"] + offset
        end = start + length
        first, last = start // batch_bytes, (end - 1) // batch_bytes
        chunks = []
        for base, guess in pred.device_batches(meta["bytes"], limit=last - first + 1,
                                                start_batch=first):
            chunks.append(guess[max(0, start - base):end - base].cpu().numpy().tobytes())
        results.append(b"".join(chunks).hex())
    return dict(predictions=results)


def restore(meta, data, output):
    # Validate paths and layout before decoding to a temporary sibling directory.
    paths = set()
    offset = 0
    dirs = set(meta["dirs"])
    for name in [*meta["dirs"], *(entry["path"] for entry in meta["files"])]:
        validate_path(name)
        if name in paths or any(parent.as_posix() not in dirs
                                for parent in PurePosixPath(name).parents
                                if parent.parts):
            raise ValueError(f"Invalid directory layout at {name}")
        paths.add(name)
    if sha256(data).hexdigest() != meta["sha256"]:
        raise ValueError("Recovered byte stream SHA-256 does not match")
    if os.path.lexists(output):
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        tree = Path(tmp) / "tree"
        tree.mkdir()
        for name in sorted(dirs):
            (tree / name).mkdir()
        for entry in meta["files"]:
            end = offset + entry["length"]
            if entry["offset"] != offset or not offset <= end <= len(data):
                raise ValueError(f"Invalid file offset or length at {entry['path']}")
            chunk = data[offset:end]
            if sha256(chunk).hexdigest() != entry["sha256"]:
                raise ValueError(f"File SHA-256 mismatch at {entry['path']}")
            (tree / entry["path"]).write_bytes(chunk)
            offset = end
        if offset != len(data):
            raise ValueError("File lengths do not match recovered byte count")
        tree.rename(output)


def unpack(args):
    start = time.perf_counter()
    meta, weights, payload = read_archive(args.archive)
    size, mode = meta["bytes"], meta["mode"]
    import_seconds = 0.0
    if mode != "zstd":
        import_start = time.perf_counter()
        __import__("torch")
        import_seconds = time.perf_counter() - import_start
    pred, residual = None, None
    predict_seconds = 0.0
    if mode in ("xor", "zstd"):
        if zstd.frame_content_size(payload) != size:
            raise ValueError("Compressed stream has an unexpected uncompressed length")
        residual = zstd.ZstdDecompressor().decompress(payload, allow_extra_data=False)
    if mode == "zstd":
        if weights:
            raise ValueError("Unexpected weights in zstd archive")
        data = memoryview(residual)
    else:
        if mode == "weights" and payload:
            raise ValueError("Unexpected residual in weights-only archive")
        pred = load_predictor(meta, weights, args.device)
        data = np.empty(size, dtype=np.uint8)
        delta = np.frombuffer(residual, dtype=np.uint8) if mode == "xor" else None
        inference_start = time.perf_counter()
        for offset, guess in pred.batches(size):
            end = offset + guess.size
            if delta is None:
                data[offset:end] = guess
            else:
                np.bitwise_xor(guess, delta[offset:end], out=data[offset:end])
        predict_seconds = time.perf_counter() - inference_start
        data = memoryview(data)
    restore(meta, data, args.output)
    seconds = time.perf_counter() - start - import_seconds
    return dict(mode=mode, source_bytes=size, decode_seconds=seconds,
                decode_MB_s=size / seconds / 1e6, sha256=meta["sha256"], verified=True,
                decode_predict_seconds=predict_seconds,
                decode_peak_gpu_MiB=pred.peak() if pred else None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    enc = sub.add_parser("encode")
    enc.add_argument("source", type=Path)
    enc.add_argument("archive", type=Path)
    enc.add_argument("--mode", choices=MODES, default="xor")
    enc.add_argument("--checkpoint", type=Path)
    enc.add_argument("--dtype", choices=DTYPE_NAMES, default="fp32")
    enc.add_argument("--batch", type=int, default=256)
    enc.add_argument("--threads", type=int, default=4)
    enc.add_argument("--level", type=int, default=3)
    enc.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    dec = sub.add_parser("decode")
    dec.add_argument("archive", type=Path)
    dec.add_argument("output", type=Path)
    dec.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    verify = sub.add_parser("verify")
    verify.add_argument("source", type=Path)
    verify.add_argument("restored", type=Path)
    preview = sub.add_parser("preview", help="predict file byte ranges from model weights alone")
    preview.add_argument("archive", type=Path)
    preview.add_argument("requests", type=Path)
    preview.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    try:
        if args.command == "encode":
            result = pack(args)
        elif args.command == "decode":
            result = unpack(args)
        elif args.command == "preview":
            result = previews(args)
        else:
            result = compare(args.source, args.restored)
    except (OSError, ValueError, KeyError, RuntimeError, struct.error, zstd.ZstdError) as err:
        parser.exit(1, f"{err}\n")
    print(json.dumps(result))
    if not result.get("packed", True):
        sys.exit(2)


if __name__ == "__main__":
    main()
