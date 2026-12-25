"""Produce a new final text using one U+001E per run of punctuation and whitespace."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory
import unicodedata

import numpy as np

from corpus import compare, tokenize
from separator_probe import separator_mask
from tokenizer import frequency_tokens

MARKER = 0x1E


def collapse(raw, boundaries=None):
    """Optionally map sorted file byte offsets into the new concatenated stream."""
    text = raw.decode("utf-8", "surrogateescape")
    chars, separators, continuation = separator_mask(text)
    kept = ~continuation
    if boundaries is not None:
        # A codepoint spanning two input files belongs to the first of them.
        # A separator run spanning multiple files also belongs to its first file.
        length = 1 + (chars > 127).astype("u1") + (chars > 2047) + (chars > 65535)
        length[(chars >= 0xDC80) & (chars <= 0xDCFF)] = 1
        offsets = np.empty(chars.size + 1, dtype="<i8")
        offsets[0] = 0
        np.cumsum(length, dtype=offsets.dtype, out=offsets[1:])
        positions = np.searchsorted(offsets, boundaries)
        length[separators] = 1
        length[continuation] = 0
        np.cumsum(length, dtype=offsets.dtype, out=offsets[1:])
        boundaries = offsets[positions].tolist()
    result = chars[kept]
    result[separators[kept]] = MARKER
    data = result.tobytes().decode("utf-32-le", "surrogatepass").encode("utf-8", "surrogateescape")
    return data, boundaries


def save_or_verify(path, data):
    """Refuse to replace different input, allow rerunning on a matching target."""
    if path.is_symlink():
        raise ValueError(f"Refusing symlink as output: {path}")
    if path.exists():
        if path.read_bytes() != data:
            raise FileExistsError(f"Different data at {path}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent) as temp:
        temp.write(data)
        temp.flush()
        path.hardlink_to(temp.name)


def write_tree(output, manifest, data, boundaries):
    if output.is_symlink():
        raise ValueError("The output directory cannot be a symbolic link")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        tree = Path(tmp) / "normalized"
        tree.mkdir()
        for name in manifest["dirs"]:
            (tree / name).mkdir()
        for entry, left, right in zip(manifest["files"], boundaries[:-1], boundaries[1:], strict=True):
            (tree / entry["path"]).write_bytes(memoryview(data)[left:right])
        if output.exists():
            compare(tree, output)
        else:
            tree.rename(output)


def export_vocabulary(folder, data, summary):
    vocab, ids = frequency_tokens(data)
    counts = np.bincount(ids, minlength=len(vocab))
    lines = ["id\tcodepoint\tcharacter\tcount\n"]
    for index, (cp, count) in enumerate(zip(vocab, counts, strict=True)):
        shown = chr(cp)
        if cp == MARKER:
            shown = "〈分隔〉"
        elif not shown.isprintable():
            shown = ascii(shown)[1:-1]
        lines.append(f"{index}\tU+{cp:04X}\t{shown}\t{count}\n")
    summary.update(tokens=int(ids.size), symbols=int(vocab.size), marker="U+001E",
                   placeholders=int(counts[vocab == MARKER].sum()),
                   order="descending frequency, then ascending Unicode code point",
                   unicode_version=unicodedata.unidata_version, padding_id=int(vocab.size))
    if folder is not None:
        save_or_verify(folder / "vocab.tsv", "".join(lines).encode("utf-8"))
        save_or_verify(folder / "tokenizer.json", (json.dumps(summary, indent=2) + "\n").encode())


def normalize(source, output, tokenizer_dir=None, tree=False):
    for path in (output, tokenizer_dir):
        if path is not None and (path.resolve().is_relative_to(source.resolve())
                                 or source.resolve().is_relative_to(path.resolve())):
            raise ValueError("Keep output paths separate from the original corpus")
    if tokenizer_dir is not None and (tokenizer_dir.resolve().is_relative_to(output.resolve())
                                      or output.resolve().is_relative_to(tokenizer_dir.resolve())):
        raise ValueError("Keep vocabulary files outside the normalized corpus")
    manifest, raw = tokenize(source)
    if not raw:
        raise ValueError("Use a nonempty input")
    offsets = [entry["offset"] for entry in manifest["files"]] + [len(raw)] if tree else None
    data, boundaries = collapse(raw, offsets)
    if tree:
        write_tree(output, manifest, data, boundaries)
    else:
        save_or_verify(output, data)
    summary = dict(source_bytes=len(raw), source_files=len(manifest["files"]),
                   source_sha256=manifest["sha256"], target_bytes=len(data),
                   target_sha256=sha256(data).hexdigest(), tree=tree)
    export_vocabulary(tokenizer_dir, data, summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--tree", action="store_true", help="preserve the paths in a new directory")
    parser.add_argument("--tokenizer-dir", type=Path, help="export a readable vocabulary and counts")
    args = parser.parse_args()
    print(json.dumps(normalize(args.source, args.output, args.tokenizer_dir, args.tree)))


if __name__ == "__main__":
    main()
