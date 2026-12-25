"""Check the portable normalized corpus and optionally write its single file and article slices."""
import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import zstandard as zstd

TARGET = "2d12ba1a3b66309595fbec26ab711be839a2a627c6ebffb150caa8d4efef98fe"
SOURCE = "80607927f23e6a242d7f58274994106a3644fa5063f8722338b3f5f3187f2947"
SHARD = "853ddf4a138c792ad7386d6de831788f96326c03e1e3349f7a315498392e8b56"
SIZE, POINTS = 99716595, 39630696


def check(ok, label):
    if not ok:
        raise ValueError(f"Corpus check failed at {label}")


def read_dataset(root):
    """Return the exact bytes and a checked slice index. No wiki text is inferred."""
    p = json.loads((root / "provenance.json").read_text(encoding="utf-8"))
    check(p["shard_sha256"] == SHARD and p["source_sha256"] == SOURCE
          and p["rows_inclusive"] == [0, 11692] and p["target_sha256"] == TARGET
          and p["target_bytes"] == SIZE and p["tokens"] == POINTS, "provenance")
    for file, key in (("articles.tsv", "article_index"), ("tokenizer/vocab.tsv", "vocab"),
                      ("wiki30m.txt.zst", "transport")):
        check(sha256((root / file).read_bytes()).hexdigest() == p[key+"_sha256"], file)
    frame = (root / "wiki30m.txt.zst").read_bytes()
    check(zstd.frame_content_size(frame) == SIZE, "target size")
    data = zstd.ZstdDecompressor().decompress(frame, max_output_size=SIZE, allow_extra_data=False)
    check(len(data) == SIZE and sha256(data).hexdigest() == TARGET, "target bytes")
    with (root / "articles.tsv").open(encoding="utf-8", newline="") as file:
        index = list(csv.DictReader(file, delimiter="\t"))
    cursor = raw = chars = han = 0
    cuts = []
    check(len(index) == 11693, "article count")
    for i, row in enumerate(index):
        name = f"{i:08d}.txt"
        check(row["path"] == name and int(row["row"]) == i
              and int(row["target_start"]) == cursor and int(row["raw_start"]) == raw, name)
        end = cursor + int(row["target_bytes"])
        chunk = data[cursor:end]
        length = len(chunk.decode("utf-8"))
        check(cursor <= end <= SIZE and sha256(chunk).hexdigest() == row["target_sha256"]
              and int(row["target_characters"]) == length, name)
        cuts.append((name, cursor, end))
        cursor = end
        raw += int(row["raw_bytes"])
        han += int(row["han"])
        chars += length
    check((cursor, raw, chars, han) == (SIZE, 108968229, POINTS, 30000177), "article totals")
    return data, cuts


def prepare(root, target, pieces):
    data, cuts = read_dataset(root)
    if target:
        check(target.name == "wiki30m.txt", "target filename")
        if target.is_symlink() or (target.exists() and target.read_bytes() != data):
            raise FileExistsError(target)
        if not target.exists():
            target.parent.mkdir(exist_ok=True, parents=True)
            with target.open("xb") as f:
                f.write(data)
    if pieces:
        if pieces.exists() or pieces.is_symlink():
            raise FileExistsError(f"Use a new folder for normalized article slices: {pieces}")
        pieces.parent.mkdir(exist_ok=True, parents=True)
        with TemporaryDirectory(dir=pieces.parent) as tmp:
            stage = Path(tmp) / "pieces"
            stage.mkdir()
            for name, start, end in cuts:
                (stage / name).write_bytes(data[start:end])
            stage.rename(pieces)
    print(f"{len(data):,} bytes, {len(cuts):,} normalized articles, SHA-256 {TARGET}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--target", type=Path, help="write wiki30m.txt or check an existing copy")
    parser.add_argument("--pieces", type=Path, help="new folder for normalized slices used only for ordering")
    args = parser.parse_args()
    prepare(args.dataset, args.target, args.pieces)
