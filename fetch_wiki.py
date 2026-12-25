"""Fetch complete Chinese Wikipedia article texts from the Hugging Face viewer."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import file_digest, sha256
from itertools import islice
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory
import time
from urllib.parse import urlencode
from urllib.request import urlopen

DATASET = "wikimedia/wikipedia"
CONFIG = "20231101.zh"
ENDPOINT = "https://datasets-server.huggingface.co/rows"
REVISION = "b04c8d1ceb2f5cd4588862100d08de323dccfbaa"
SHARD = "20231101.zh/train-00000-of-00006.parquet"
SHARD_SHA256 = "853ddf4a138c792ad7386d6de831788f96326c03e1e3349f7a315498392e8b56"
HAN = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff"
                 r"\U00020000-\U0002fa1f\U00030000-\U000323af]+")


def fetch_page(page):
    offset, length = page
    query = urlencode(dict(dataset=DATASET, config=CONFIG, split="train",
                           offset=offset, length=length))
    for attempt in range(4):
        try:
            with urlopen(f"{ENDPOINT}?{query}", timeout=45) as response:
                return json.load(response)["rows"]
        except (OSError, ValueError):
            if attempt == 3:
                raise
            time.sleep(2 ** attempt)


def viewer_rows(args):
    pages = [(args.offset + base, min(32, args.count - base))
             for base in range(0, args.count, 32)]
    count = 0
    with ThreadPoolExecutor(max_workers=4) as pool:
        for rows in pool.map(fetch_page, pages):
            for item in rows:
                idx = item["row_idx"]
                if idx != args.offset + count or "text" in item["truncated_cells"]:
                    raise ValueError(f"Missing row or truncated article at row {idx}")
                row = item["row"]
                yield idx, row["id"], row["text"]
                count += 1
    if count != args.count:
        raise ValueError(f"Expected {args.count} complete rows, got {count}")


def parquet_rows(path, offset):
    from pyarrow.parquet import ParquetFile

    idx = 0
    for batch in ParquetFile(path).iter_batches(batch_size=64, columns=["id", "text"]):
        for row in batch.to_pylist():
            if idx >= offset:
                yield idx, row["id"], row["text"]
            idx += 1


def save(args, rows, revision, download):
    entries = []
    digest = sha256()
    chars = han = 0
    if args.output.exists():
        raise FileExistsError(args.output)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output.parent) as tmp:
        out = Path(tmp) / "articles"
        out.mkdir()
        for idx, article_id, article in rows:
            name = f"{idx:08d}.txt"
            data = article.encode("utf-8")
            (out / name).write_bytes(data)
            digest.update(data)
            chars += len(article)
            han += sum(map(len, HAN.findall(article)))
            entries.append(dict(row=idx, id=article_id, path=name, length=len(data),
                                sha256=sha256(data).hexdigest()))
            if args.min_han and han >= args.min_han:
                break
        if args.min_han and han < args.min_han:
            raise ValueError(f"Only {han} Han characters available")
        if args.count and len(entries) != args.count:
            raise ValueError(f"Expected {args.count} articles, got {len(entries)}")
        out.rename(args.output)
    source = dict(dataset=DATASET, config=CONFIG, split="train", files=entries,
                  revision=revision, characters=chars, han_characters=han,
                  bytes=sum(entry["length"] for entry in entries),
                  sha256=digest.hexdigest())
    if revision:
        source.update(parquet=SHARD, download=download)
    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    args.manifest.write_text(json.dumps(source, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(dict(articles=len(entries), **{k: v for k, v in source.items() if k != "files"})))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--count", type=int)
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--parquet", type=Path, help="local copy of the pinned first shard")
    parser.add_argument("--min-han", type=int, help="stop after reaching this many Han characters")
    parser.add_argument("--manifest", type=Path, required=True)
    args = parser.parse_args()
    if args.offset < 0 or args.count is not None and args.count < 1:
        parser.error("count must be positive and offset nonnegative")
    if args.min_han is not None and (not args.parquet or args.min_han < 1 or args.count):
        parser.error("use positive --min-han with --parquet and without --count")
    if args.manifest.resolve().is_relative_to(args.output.resolve()):
        parser.error("place the source manifest outside the corpus directory")
    if args.parquet:
        with args.parquet.open("rb") as shard:
            if file_digest(shard, "sha256").hexdigest() != SHARD_SHA256:
                raise ValueError("Parquet file differs from the pinned first shard")
        rows = parquet_rows(args.parquet, args.offset)
        save(args, islice(rows, args.count) if args.count else rows,
             REVISION, dict(parquet_sha256=SHARD_SHA256))
    else:
        args.count = args.count or 64
        save(args, viewer_rows(args), None, None)


if __name__ == "__main__":
    main()
