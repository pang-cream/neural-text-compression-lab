"""Attribute the incorrect positions in a verified anchor-only bridge archive."""
import argparse
import json
from pathlib import Path

import numpy as np

from bridge_codec import load_archive, unpack
from corpus import tokenize
from tokenizer import frequency_tokens


def analyze(archive, tokens, digest):
    spec, data = load_archive(archive)
    model = spec["model"]
    if model.get("hint_bits") or model.get("architecture") != "bridge":
        raise ValueError("This analysis uses the unhinted model's bitmap and actual replacement IDs")
    if json.loads(unpack(data["manifest"]))["normalized_sha256"] != digest:
        raise ValueError("Use the training input for this archive")
    actual = tokens[1::2]
    mask_size = (len(actual) + 7) // 8
    corrections = unpack(data["edits"])
    mask = np.unpackbits(np.frombuffer(corrections, dtype=np.uint8, count=mask_size),
                         count=len(actual), bitorder="little").view(bool)
    labels = np.frombuffer(corrections, dtype="u1" if spec["symbols"] <= 256 else "<u2", offset=mask_size)
    if not np.array_equal(actual[mask], labels):
        raise ValueError("Bitmap and stored corrections do not match the original")
    block = model["block"]
    experts = model.get("experts", 1)
    blocks = (len(tokens) + block - 1) // block
    sentinel = model["symbols"]
    x = np.full((blocks, block//2), sentinel, dtype="<u2")
    x.ravel()[:len(tokens[::2])] = tokens[::2]
    size = model.get("embedding_rows") or sentinel
    if size < sentinel:
        x = np.where(x == sentinel, size, x % size).astype("<u2")
    expert = np.empty(blocks, dtype="<u2")
    for i in range(experts):
        expert[i*blocks//experts:(i+1)*blocks//experts] = i
    keys = np.column_stack((expert, x))
    _, group, count = np.unique(keys.view(f"V{keys.shape[1]*2}").ravel(), return_inverse=True,
                                return_counts=True)
    repeated = count[group] > 1
    errors = np.flatnonzero(mask)
    error_blocks = errors // (block // 2)
    unique_bad, frequency = np.unique(error_blocks, return_counts=True)
    occurrence = np.bincount(actual, minlength=sentinel)
    rare_head = max(0, (sentinel - model["direct"]) // 128)
    direct = sentinel - rare_head * 128
    return dict(archive=archive.name, targets=len(actual), errors=len(errors),
                body_errors=int(np.count_nonzero(labels != spec["marker_id"])),
                affected_blocks=len(unique_bad), repeated_anchor_errors=int(repeated[error_blocks].sum()),
                blocks_with_multiple_errors=int(np.count_nonzero(frequency > 1)),
                direct_characters=direct, rare_head_errors=int(np.count_nonzero(labels >= direct)),
                rare_head_targets=int(np.count_nonzero(actual >= direct)),
                targets_with_ten_or_fewer_occurrences=int(np.count_nonzero(occurrence[actual] <= 10)),
                errors_with_ten_or_fewer_occurrences=int(np.count_nonzero(occurrence[labels] <= 10)),
                by_expert=np.bincount(expert[error_blocks], minlength=experts).tolist(),
                by_position=np.bincount(errors % (block // 2), minlength=block // 2).tolist())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("training_input", type=Path)
    parser.add_argument("archives", nargs="+", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if (args.output.resolve().is_relative_to(args.training_input.resolve())
            or args.output.resolve() in [p.resolve() for p in args.archives]):
        parser.error("Keep the output separate from the archives and training corpus")
    meta, raw = tokenize(args.training_input)
    _, tokens = frequency_tokens(raw)
    results = [analyze(path, tokens, meta["sha256"]) for path in args.archives]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, indent=2) + "\n")
    for row in results:
        print(json.dumps({key: value for key, value in row.items() if not key.startswith("by_")}))


if __name__ == "__main__":
    main()
