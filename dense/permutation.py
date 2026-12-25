"""Encoder-only character reordering. The resulting vocabulary is stored in full."""
import numpy as np


def distributions(ids, n, neighbors=1024):
    # Square-root probability vectors give the Hellinger distance for contexts.
    # Reserve the last column for rare neighbors so frequency enters the split.
    k = min(neighbors, n)
    vectors = []
    for center, other in ((ids[1:],ids[:-1]),(ids[:-1],ids[1:])):
        keep = center < n
        keys = center[keep].astype(np.int32)*(k+1) + np.minimum(k, other[keep])
        counts = np.bincount(keys, minlength=n*(k+1)).reshape(n,k+1).astype(np.float32)
        counts /= np.maximum(1., counts.sum(axis=1,keepdims=True))
        vectors.append(np.sqrt(counts))
    return np.hstack(vectors)


def binary_order(ids, n, policy):
    if policy not in ("cluster", "bands"):
        raise ValueError("Expected cluster or bands")
    vectors = distributions(ids, n)
    counts = np.bincount(ids, minlength=n)[:n]
    reliability = np.maximum(counts,1).astype(np.float32)**.25

    def partition(rows):
        if len(rows) <= 3:
            return rows
        x = vectors[rows]
        factor = reliability[rows,None]
        center = x[0]
        other = x[np.argmin(np.einsum("ij,j->i",x,center))]
        mid = len(rows)//2
        for _ in range(4):
            dist = np.einsum("ij,j->i",x,center-other)
            split = np.argsort(-dist, kind="stable")
            a,b = split[:mid],split[mid:]
            center = (x[a]*factor[a]).sum(0)
            other = (x[b]*factor[b]).sum(0)
            center /= np.maximum(np.linalg.norm(center),1e-9)
            other /= np.maximum(np.linalg.norm(other),1e-9)
        left, right = rows[a],rows[b]
        if counts[left].sum()<counts[right].sum():
            left,right = right,left
        return np.concatenate((partition(left),partition(right)))

    ranks = np.arange(n)
    if policy=="cluster":
        return partition(ranks)
    boundaries = [i for i in (32,64,128,256,512,1024,2048,4096) if i<n]
    return np.concatenate([partition(rows) for rows in np.split(ranks,boundaries)])


def permute(vocab, ids, size, policy, extras=None):
    """Keep the direct/escape cutoff fixed. Reorder only directly coded entries."""
    total = len(vocab) if extras is None else len(extras)
    direct = min(total, size-(128 if size==256 else 64))
    roots = np.arange(total)
    if policy=="script":
        def family(i):
            c = chr(vocab[i])
            if c == "\x1e":
                return (0,0)
            if c.isascii() and c.isdigit():
                return (1,ord(c))
            if c.isascii():
                return (2,ord(c))
            if "\u3400" <= c <= "\u9fff":
                return (3,i)
            return (4,ord(c))
        roots[:direct] = sorted(roots[:direct],key=family)
    elif policy=="unicode":
        roots[:direct] = np.argsort(vocab[:direct])
    elif policy in ("cluster","bands"):
        roots[:direct] = binary_order(ids,direct,policy)
    else:
        from dense.tree import learn
        roots[:direct] = learn(ids,direct,policy)
    inverse = np.empty(total,dtype="<u2")
    inverse[roots] = np.arange(total,dtype="<u2")
    new_ids = inverse[ids]
    if extras is None:
        return vocab[roots],new_ids,None
    starts = total+np.cumsum(extras, dtype="<u4")-extras
    tail = [int(starts[k])+j for k in roots for j in range(int(extras[k]))]
    return np.concatenate((vocab[roots],vocab[np.asarray(tail,dtype=int)])),new_ids,extras[roots]
