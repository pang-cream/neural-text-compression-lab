"""Rebuild the attribution index and check the exact experiment target from the pinned shard."""
import argparse
import csv
from hashlib import file_digest, sha256
from itertools import islice
import json
from pathlib import Path
import unicodedata

from pyarrow.parquet import ParquetFile
import zstandard as zstd

from fetch_wiki import CONFIG, DATASET, HAN, REVISION, SHARD, SHARD_SHA256
from normalize_text import collapse, export_vocabulary, save_or_verify
from separator_probe import separator_pattern

COUNT = 11693
RAW = "80607927f23e6a242d7f58274994106a3644fa5063f8722338b3f5f3187f2947"
TARGET = "2d12ba1a3b66309595fbec26ab711be839a2a627c6ebffb150caa8d4efef98fe"


def require(condition, msg):
    if not condition:
        raise ValueError(msg)


def file_sha(path):
    with path.open("rb") as f:
        return file_digest(f, "sha256").hexdigest()


def build(work, out):
    data = work / "data"
    shard = data / "sources/wikipedia-zh-00000.parquet"
    manifest = json.loads((data / "manifests/wiki30m-source.json").read_text())
    require(file_sha(shard) == SHARD_SHA256, "Wrong Parquet file")
    require((manifest["dataset"], manifest["config"], manifest["revision"], manifest["split"],
             manifest["parquet"], manifest["download"]["parquet_sha256"]) ==
            (DATASET, CONFIG, REVISION, "train", SHARD, SHARD_SHA256), "Wrong source manifest")
    files = manifest["files"]
    require(len(files) == COUNT, "Unexpected number of articles")
    require(sorted(p.name for p in (data / "wiki30m").iterdir()) == [e["path"] for e in files],
            "Unexpected directory entries")
    sources = ParquetFile(shard)
    it = (row for batch in sources.iter_batches(batch_size=64, columns=["id", "url", "title", "text"])
          for row in batch.to_pylist())
    han = chars = 0
    raw = bytearray()
    rows = []
    for i, (entry, row) in enumerate(zip(files, islice(it, COUNT), strict=True)):
        text = row["text"]
        b = text.encode()
        name = f"{i:08d}.txt"
        article_id = str(row["id"])
        item_sha = sha256(b).hexdigest()
        require(entry == dict(row=i, id=article_id, path=name, length=len(b), sha256=item_sha)
                and b == (data / "wiki30m" / name).read_bytes(), f"Article mismatch at row {i}")
        require(han < 30000000, "Should have stopped at the previous article")
        count = sum(map(len, HAN.findall(text)))
        han += count
        chars += len(text)
        require(article_id.isdecimal() and row["url"].startswith("https://zh.wikipedia.org/"),
                "Not a Chinese Wikipedia article")
        # Keep title as a JSON string, so it cannot be interpreted as a spreadsheet formula.
        rows.append(dict(row=i, path=name, page_id=article_id,
                         title_json=json.dumps(row["title"], ensure_ascii=False),
                         page_url=row["url"],
                         history_url=f"https://zh.wikipedia.org/w/index.php?curid={article_id}&action=history",
                         raw_start=len(raw), raw_bytes=len(b), raw_characters=len(text), han=count,
                         raw_sha256=item_sha))
        raw.extend(b)
    require(han == 30000177 == manifest["han_characters"] and chars == manifest["characters"]
            and len(raw) == manifest["bytes"] and sha256(raw).hexdigest() == RAW == manifest["sha256"],
            "The concatenated source differs")
    offsets = [r["raw_start"] for r in rows] + [len(raw)]
    target, edges = collapse(raw, offsets)
    require(sha256(target).hexdigest() == TARGET and target == (data / "wiki30m-normalized/wiki30m.txt").read_bytes(),
            "Wrong normalization. Reproduce the dataset using Unicode 15.0.0")
    text = raw.decode()
    pattern = separator_pattern()
    # Independently compare to a regex reference, including runs across articles.
    reference, runs = pattern.subn("\x1e", text)
    require(reference.encode() == target and "\x1e" not in text, "Unexpected marker or separator logic")
    for entry, a, b in zip(rows, edges[:-1], edges[1:], strict=True):
        normalized = target[a:b]
        entry.update(target_start=a, target_bytes=b-a, target_characters=len(normalized.decode()),
                     target_sha256=sha256(normalized).hexdigest())
    out.mkdir(exist_ok=True, parents=True)
    with (out / "articles.tsv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    meta = dict(source_bytes=len(raw), source_files=COUNT, source_sha256=RAW, target_bytes=len(target),
                target_sha256=TARGET, tree=False)
    export_vocabulary(out / "tokenizer", target, meta)
    require(meta["placeholders"] == runs and meta["tokens"] == len(reference), "Tokenizer mismatch")
    # Match the level and thread count of the zstd baseline. Ship just its standard frame.
    packed = zstd.ZstdCompressor(level=22, write_checksum=True, threads=8).compress(target)
    require(zstd.ZstdDecompressor().decompress(packed, allow_extra_data=False) == target,
            "Dataset transport check failed")
    save_or_verify(out / "wiki30m.txt.zst", packed)
    info = dict(**meta, dataset=DATASET, config=CONFIG, split="train", revision=REVISION, shard=SHARD,
                shard_sha256=SHARD_SHA256, shard_bytes=shard.stat().st_size, shard_rows=sources.metadata.num_rows,
                rows_inclusive=[0, COUNT-1], raw_characters=chars, han_characters=han,
                han_regex=HAN.pattern, han_before_last=han-rows[-1]["han"], omitted_codepoints=chars-len(reference),
                non_placeholder_characters=len(reference)-runs, article_index_sha256=file_sha(out / "articles.tsv"),
                transport_bytes=len(packed), transport_sha256=sha256(packed).hexdigest(),
                vocab_sha256=file_sha(out / "tokenizer/vocab.tsv"),
                data_url=f"https://huggingface.co/datasets/{DATASET}/resolve/{REVISION}/{SHARD}",
                card_url=f"https://huggingface.co/datasets/{DATASET}/blob/{REVISION}/README.md",
                unicode_database=unicodedata.unidata_version, transport_zstd_level=22,
                transport_zstd_threads=8)
    save_or_verify(out / "provenance.json", (json.dumps(info, indent=2) + "\n").encode())
    return info


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, default=Path("work"))
    parser.add_argument("--out", type=Path, default=Path("work/delivery/round2/dataset"))
    args = parser.parse_args()
    print(json.dumps(build(args.work, args.out), indent=2))
