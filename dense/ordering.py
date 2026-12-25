"""Article order is encoder side information. Both lengths and the permutation are coded."""
from hashlib import sha256
import struct
import sys

import numpy as np


def lengths_for(originals, target):
    from corpus import tokenize
    from normalize_text import collapse
    manifest, raw = tokenize(originals)
    offsets = [f["offset"] for f in manifest["files"]] + [len(raw)]
    data, edges = collapse(raw, offsets)
    if data != target:
        raise ValueError("Article boundaries do not describe this normalized file")
    # Map byte offsets, including runs spanning files, to character offsets.
    # collapse always assigns a split code point to its first file.
    return np.asarray([len(data[a:b].decode("utf8", "surrogateescape"))
                       for a, b in zip(edges[:-1], edges[1:], strict=True)], dtype="<u4")


def cluster(ids, lengths):
    """Greedy nearest-article traversal on sparse TF-IDF bigrams."""
    from scipy import sparse
    if sum(map(int, lengths)) != len(ids):
        raise ValueError("Invalid article lengths")
    starts = np.cumsum(lengths, dtype=np.int64)
    n = len(starts)
    cols, counts = [], []
    offsets = [0]
    a = 0
    for b in starts:
        x = ids[a:b].astype(np.uint32)
        keys, freq = np.unique((x[1:] << 16) | x[:-1], return_counts=True)
        cols.append(keys)
        counts.append(freq.astype(np.float32))
        offsets.append(offsets[-1]+len(keys))
        a = b
    words, ids_compact, df = np.unique(np.concatenate(cols), return_inverse=True, return_counts=True)
    del cols
    # Exclude unique and ubiquitous pairs. Later vertices get the maximum
    # similarity to any of the most recent articles with exponential decay.
    tf = np.concatenate(counts)
    del counts
    idf = np.log((n+1)/(df+1))
    idf[(df < 2) | (df > max(3, n // 100))] = 0.
    vals = np.sqrt(tf) * idf[ids_compact].astype(np.float32)
    terms = sparse.csr_matrix((vals, ids_compact, offsets), shape=(n, len(words)))
    terms.eliminate_zeros()
    norm = np.sqrt(np.asarray(terms.multiply(terms).sum(axis=1)).ravel())
    terms = terms.multiply(1 / np.maximum(norm, 1e-6)[:, None]).tocsr()
    reverse = terms.T.tocsr()
    scores = np.zeros((n,n), dtype=np.float32)
    for i in range(0, n, 512):
        scores[i:i+512] = (terms[i:i+512] @ reverse).toarray()
    order = np.empty(n, dtype="<u4")
    available = np.ones(n, dtype=bool)
    recent = np.zeros(n, dtype=np.float32)
    # Start with the longest article so the first updates have continuous text.
    cur = int(np.argmax(lengths))
    for i in range(n):
        order[i] = cur
        available[cur] = False
        recent *= 0.68
        recent += scores[cur]
        recent[~available] = -1
        cur = int(np.argmax(recent))
    return order


def serialize(lengths, order):
    if len(lengths) > 65535 or int(np.max(lengths)) >= 2**32:
        raise ValueError("Article index supports at most 65535 articles with 32-bit lengths")
    if not np.array_equal(np.sort(order), np.arange(len(lengths))):
        raise ValueError("Invalid article permutation")
    small = int(np.max(lengths)) < 65536
    return (struct.pack("<HB", len(order), int(small))
            + lengths.astype("<u2" if small else "<u4").tobytes() + order.astype("<u2").tobytes())


def arrange(values, blob, inverse=False):
    if not blob:
        return values
    n, small = struct.unpack_from("<HB", blob)
    if not n or small > 1 or len(blob) != 3 + n * (4 if small else 6):
        raise ValueError("Damaged article index")
    lengths = np.frombuffer(blob, "<u2" if small else "<u4", count=n, offset=3)
    order = np.frombuffer(blob, "<u2", count=n, offset=len(blob)-2*n)
    if lengths.sum() != len(values) or not np.array_equal(np.sort(order), np.arange(n)):
        raise ValueError("Damaged lengths or permutation")
    if inverse:
        lengths, order = lengths[order], np.argsort(order)
    pieces = np.split(values, np.cumsum(lengths, dtype=np.int64)[:-1])
    return np.concatenate([pieces[i] for i in order])


def make_index(ids, raw, originals, method="pair"):
    lengths = lengths_for(originals, raw)
    if method=="trigram":
        from dense.route import cluster as optimize
        perm=optimize(ids,lengths)
    elif method=="pair":
        perm=cluster(ids,lengths)
    else:
        raise ValueError("Unknown article ordering")
    index = serialize(lengths, perm)
    if not np.array_equal(arrange(arrange(ids, index), index, inverse=True), ids):
        raise ValueError("Article order is not reversible")
    print(f"Reordered {len(perm)} articles, index SHA-256 {sha256(index).hexdigest()}", file=sys.stderr, flush=True)
    return index
