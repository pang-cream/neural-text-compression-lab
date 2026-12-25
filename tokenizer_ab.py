"""Compare byte IDs and Unicode codepoint IDs on the same address-conditioned model."""
import argparse
import json
from math import isqrt
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
import zstandard as zstd

from codec import HEADER, header_bytes, restore
from corpus import compare, tokenize
from model import ByteLSTM, configure
from tokenizer import VOCAB, codepoint_ids, decode_codepoints

MAGIC = b"BLTOK001"


class CodepointLSTM(ByteLSTM):
    def __init__(self, block, hidden, blocks, symbols):
        super().__init__(block, hidden, blocks, head="nibble")
        self.symbols = symbols
        self.base = isqrt(symbols - 1) + 1
        self.output = nn.Linear(2 * hidden, 2 * self.base)

    def loss(self, scores, target):
        valid = target != self.symbols
        hi = (target // self.base).masked_fill(~valid, -100)
        lo = (target % self.base).masked_fill(~valid, -100)
        digits = torch.stack((hi, lo), dim=-1).flatten()
        return 2 * F.cross_entropy(scores.reshape(-1, self.base), digits)

    def byte_values(self, scores):
        hi, lo = scores.unflatten(-1, (2, self.base)).argmax(-1).unbind(-1)
        return (hi * self.base + lo).clamp_max(self.symbols - 1)


def new_model(spec):
    if spec["mode"] == "codepoint":
        return CodepointLSTM(spec["block"], spec["hidden"], spec["blocks"], spec["symbols"])
    return ByteLSTM(spec["block"], spec["hidden"], spec["blocks"], head="nibble")


def token_dtype(spec):
    if spec["mode"] == "byte":
        return np.dtype("u1")
    return np.dtype("<u2" if spec["symbols"] <= 2**16 else "<u4")


def train(spec, tokens, epochs, batch):
    torch.manual_seed(17)
    net = new_model(spec)
    optim = torch.optim.AdamW(net.parameters(), lr=0.005)
    padded = torch.full((spec["blocks"] * spec["block"],), spec["symbols"], dtype=torch.long)
    padded[:tokens.size] = torch.from_numpy(tokens.astype(np.int64))
    blocks = padded.view(-1, spec["block"])
    start = time.perf_counter()
    for epoch in range(epochs):
        order = torch.randperm(len(blocks))
        for ids in order.split(batch):
            target = blocks[ids].T.contiguous()
            optim.zero_grad(set_to_none=True)
            loss = net.loss(net(ids), target)
            loss.backward()
            optim.step()
        print(json.dumps(dict(mode=spec["mode"], epoch=epoch + 1, loss=loss.item())),
              file=sys.stderr, flush=True)
    return net.eval(), time.perf_counter() - start


def predict(net, spec):
    predicted = np.empty(spec["token_count"], dtype=token_dtype(spec))
    block, batch = spec["block"], spec["batch"]
    index = torch.arange(batch)
    with torch.inference_mode():
        for first in range(0, spec["blocks"], batch):
            ids = (index + first).clamp_max(spec["blocks"] - 1)
            flat = net.byte_values(net(ids)).T.contiguous().view(-1).numpy()
            offset = first * block
            size = min(flat.size, predicted.size - offset)
            predicted[offset:offset + size] = flat[:size]
    return predicted


def serialize(net):
    return b"".join(param.detach().contiguous().numpy().tobytes() for param in net.parameters())


def assign(net, weights):
    values = torch.frombuffer(bytearray(weights), dtype=torch.float32)
    offset = 0
    with torch.no_grad():
        for param in net.parameters():
            size = param.numel()
            param.copy_(values[offset:offset + size].reshape(param.shape))
            offset += size
    if offset != values.numel():
        raise ValueError("Unexpected weight size")


def encode(path, manifest, spec, net, tokens, alphabet):
    start = time.perf_counter()
    weights = serialize(net)
    vocab = alphabet.tobytes() if alphabet is not None else b""
    guess = predict(net, spec)
    delta = np.bitwise_xor(guess, tokens)
    wrong = int(np.count_nonzero(delta))
    payload = zstd.ZstdCompressor(level=3, write_checksum=True).compress(delta)
    meta = dict(manifest, spec=spec, weight_bytes=len(weights), vocabulary_bytes=len(vocab))
    json_bytes = json.dumps(meta, ensure_ascii=False, separators=(",", ":")).encode()
    with path.open("wb") as dest:
        dest.write(HEADER.pack(MAGIC, len(json_bytes)))
        dest.write(json_bytes)
        dest.write(weights)
        dest.write(vocab)
        dest.write(payload)
    seconds = time.perf_counter() - start
    return dict(**spec, params=sum(p.numel() for p in net.parameters()), source_bytes=manifest["bytes"],
                weight_bytes=len(weights), vocabulary_bytes=len(vocab), payload_bytes=len(payload),
                metadata_bytes=HEADER.size + len(json_bytes), archive_bytes=path.stat().st_size,
                token_acc=1 - wrong / tokens.size, wrong_tokens=wrong,
                encode_MB_s=manifest["bytes"] / seconds / 1e6)


def decode(path, output):
    start = time.perf_counter()
    with path.open("rb") as archive:
        magic, length = HEADER.unpack(archive.read(HEADER.size))
        if magic != MAGIC:
            raise ValueError("Unexpected tokenizer pilot magic")
        meta = json.loads(archive.read(length))
        spec = meta["spec"]
        weights = archive.read(meta["weight_bytes"])
        vocab = archive.read(meta["vocabulary_bytes"])
        payload = archive.read()
    configure(torch.device("cpu"), spec["threads"], deterministic=True)
    net = new_model(spec).eval()
    assign(net, weights)
    delta = np.frombuffer(zstd.ZstdDecompressor().decompress(payload, allow_extra_data=False),
                          dtype=token_dtype(spec))
    if delta.size != spec["token_count"]:
        raise ValueError("Unexpected token count")
    tokens = np.bitwise_xor(predict(net, spec), delta)
    if spec["mode"] == "codepoint":
        raw = decode_codepoints(np.frombuffer(vocab, dtype="<u4"), tokens)
    else:
        raw = tokens.tobytes()
    restore(meta, memoryview(raw), output)
    return dict(sha256=meta["sha256"], decode_MB_s=len(raw) / (time.perf_counter() - start) / 1e6)


def experiment(args):
    configure(torch.device("cpu"), args.threads, deterministic=True)
    manifest, raw = tokenize(args.source)
    if not raw:
        raise ValueError("The pilot requires nonempty input")
    if args.output.resolve().is_relative_to(args.source.resolve()):
        raise ValueError("Write results outside the input")
    alphabet, codepoints = codepoint_ids(raw)
    if decode_codepoints(alphabet, codepoints) != raw:
        raise ValueError("Codepoint tokenizer roundtrip failed")
    byte_tokens = np.frombuffer(raw, dtype=np.uint8)
    args.output.mkdir(parents=True)
    results = {}
    for mode, tokens, vocab, symbols, block in (
        ("byte", byte_tokens, None, VOCAB, args.byte_block),
        ("codepoint", codepoints, alphabet, len(alphabet), args.char_block),
    ):
        spec = dict(mode=mode, block=block, hidden=args.hidden, symbols=symbols,
                    blocks=(tokens.size + block - 1) // block, token_count=tokens.size,
                    batch=args.batch, threads=args.threads)
        net, seconds = train(spec, tokens, args.epochs, args.batch)
        archive = args.output / f"{mode}.bltok"
        result = encode(archive, manifest, spec, net, tokens, vocab)
        result.update(train_seconds=seconds, train_tokens_s=tokens.size * args.epochs / seconds,
                      train_source_MB_s=len(raw) * args.epochs / seconds / 1e6)
        with TemporaryDirectory(dir=args.output) as tmp:
            restored = Path(tmp) / "restored"
            process = subprocess.run([sys.executable, __file__, "decode", str(archive), str(restored)],
                                     text=True, check=True, stdout=subprocess.PIPE)
            verified = compare(args.source, restored)
            result.update(json.loads(process.stdout), verified=verified["verified"])
        results[mode] = result
    payload = zstd.ZstdCompressor(level=3, write_checksum=True).compress(raw)
    header = header_bytes(dict(manifest, mode="zstd", weight_bytes=0))
    (args.output / "zstd.blstm").write_bytes(header + payload)
    results["zstd"] = dict(payload_bytes=len(payload), metadata_bytes=len(header),
                           archive_bytes=len(header) + len(payload))
    result_text = json.dumps(results, indent=2) + "\n"
    (args.output / "comparison.json").write_text(result_text, encoding="utf-8")
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    pilot = sub.add_parser("compare")
    pilot.add_argument("source", type=Path)
    pilot.add_argument("output", type=Path)
    pilot.add_argument("--byte-block", type=int, default=64)
    pilot.add_argument("--char-block", type=int, default=24)
    pilot.add_argument("--hidden", type=int, default=32)
    pilot.add_argument("--batch", type=int, default=128)
    pilot.add_argument("--epochs", type=int, default=6)
    pilot.add_argument("--threads", type=int, default=4)
    unpack = sub.add_parser("decode")
    unpack.add_argument("archive", type=Path)
    unpack.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.command == "compare":
        if min(args.byte_block, args.char_block, args.hidden, args.batch, args.epochs, args.threads) < 1:
            parser.error("block sizes, hidden size, batch, epochs and threads must be positive")
        result = experiment(args)
    else:
        result = decode(args.archive, args.output)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
