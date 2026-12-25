"""Corpus-trained binary vocabularies, stored as a permutation in the archive.

Only the encoder needs to construct this tree. Each ID's branch sequence is
its ordinary binary spelling. Positions for escaped IDs are kept fixed.
"""
import numpy as np

POLICIES = ("left", "spectral", "balanced", "divergence", "skip", "history", "topic", "pairing")


def counts(ids, n, m, lag, direction):
    source, target = ids[:-lag], ids[lag:]
    if direction:
        source, target = target, source
    ok = target < n
    keys = target[ok].astype(np.int32)*(m+1)
    keys += np.minimum(source[ok], m)
    return np.bincount(keys, minlength=n*(m+1)).reshape(n, m+1).astype(np.float32)


def learn(ids, n, policy):
    if policy not in POLICIES:
        raise ValueError("Unknown tree policy")
    if n < 4:
        return np.arange(n)
    if policy in ("history","topic","pairing"):
        return context_policy(ids,n,policy)
    m = min(2048, n)
    freq = np.bincount(ids, minlength=n)[:n].astype(np.float32)
    evidence = np.maximum(freq, 1.)**.25
    parts = []
    for d in (0,1):
        a = counts(ids, n, m, 1, d)
        a /= np.maximum(1., a.sum(axis=1, keepdims=True))
        factor = .16 if policy=="left" and d else 1.
        parts.append(a*factor)
    if policy == "skip":
        for d in (0,1):
            a = counts(ids, n, min(n,512), 2, d)
            a /= np.maximum(1., a.sum(axis=1, keepdims=True))
            parts.append(a*.4)
    probs = np.hstack(parts)
    del parts
    vectors = np.sqrt(probs)

    def split(rows):
        size = len(rows)
        if size < 4:
            return rows
        mid = size//2
        if policy in ("balanced","divergence","spectral","skip"):
            # Fill binary subtrees of power-of-two width. Only the rightmost
            # branch may be incomplete when the alphabet reserves escape IDs.
            mid = 1 << ((size-1).bit_length()-1)
        x = vectors[rows]
        w = evidence[rows, None]
        origin = x[0]
        left = origin
        right = x[np.argmin(np.einsum("ij,j->i",x,origin))]
        delta = left-right
        if policy in ("spectral","divergence","skip") and size>=8:
            # Estimate the dominant direction after subtracting the mean.
            center = np.sum(x*w,axis=0)/w.sum()
            y = (x-center)*np.sqrt(w)
            for _ in range(6):
                delta = (y@delta)@y
                delta /= max(np.linalg.norm(delta), 1.e-8)
        for step in range(5):
            if policy=="divergence" and step>=2:
                y = probs[rows]
                left, right = [(y[q]*w[q]).sum(0) for q in (a,b)]
                prior = (left+right)*.02+1.e-6
                delta = np.log(left+prior)-np.log(right+prior)
                dist = y@delta
            else:
                dist = x@delta
            ids_sorted = np.argsort(-dist,kind="stable")
            if (mid!=size-mid and freq[rows[ids_sorted[:mid]]].sum() <
                    freq[rows[ids_sorted[-mid:]]].sum()):
                ids_sorted = ids_sorted[::-1]
            a,b = ids_sorted[:mid],ids_sorted[mid:]
            if step!=4:
                left,right = [(x[q]*w[q]).sum(0) for q in (a,b)]
                delta = (left/max(np.linalg.norm(left),1.e-9)
                         - right/max(np.linalg.norm(right),1.e-9))
        a,b = rows[a],rows[b]
        if len(a)==len(b) and freq[a].sum()<freq[b].sum():
            a,b=b,a
        return np.concatenate((split(a),split(b)))

    return split(np.arange(n))


def phrase_counts(ids,n,m,reverse=False):
    """Conditional distribution of a preceding or following two-symbol phrase."""
    x=ids[::-1] if reverse else ids
    # Rank the most frequent pairs, retaining one explicit tail category.
    width=min(n,2048)
    ok=(x[:-2]<width)&(x[1:-1]<width)
    h=np.full(len(ok),width*width,dtype=np.int32)
    h[ok]=x[:-2][ok].astype(np.int32)*width+x[1:-1][ok]
    hist=np.bincount(h,minlength=width*width+1)
    top=np.argsort(-hist[:-1],kind="stable")[:m]
    ranks=np.full(len(hist),m,dtype="<u2")
    ranks[top]=np.arange(len(top))
    return collate(x[2:],ranks[h],n,m)


def collate(target,context,n,m):
    ok=target<n
    pairs=target[ok].astype(np.int32)*(m+1)+context[ok]
    return np.bincount(pairs,minlength=n*(m+1)).reshape(n,m+1).astype(np.float32)


def agglomerate(probs,freq):
    """Bottom-up grouping by similarity of the two context distributions.

    The most frequent remaining group is paired with its nearest neighbour.
    Concatenation always leaves a partial interval at the far right.
    """
    groups=[np.array([i]) for i in range(len(freq))]
    while len(groups)>1:
        n=len(groups)
        y=np.sqrt(probs)
        y/=np.maximum(1.e-8,np.linalg.norm(y,axis=1,keepdims=True))
        aff=y@y.T
        order=np.argsort(-freq,kind="stable")
        free=np.ones(n,dtype=bool)
        full=np.array([len(row)==len(groups[0]) for row in groups])
        pairs=[]
        tail=[]
        for a in order:
            if not (free[a] and full[a]):
                continue
            free[a]=False
            b=np.argmax(np.where(free&full,aff[a],-1.))
            if free[b] and full[b]:
                free[b]=False
                pairs.append((a,b))
            else:
                free[a]=True
                break
        remains=np.flatnonzero(free)
        if len(remains):
            last=np.concatenate([groups[j] for j in remains])
            f=freq[remains]
            mix=np.sum(probs[remains]*f[:,None],axis=0)/max(f.sum(),1.)
            tail=[last]
        if pairs:
            a,b=np.asarray(pairs).T
            groups=[np.r_[groups[l],groups[r]] for l,r in pairs]+tail
            x=freq[a]+freq[b]
            probs=(probs[a]*freq[a,None]+probs[b]*freq[b,None])/np.maximum(x[:,None],1.)
            freq=x
            if tail:
                freq=np.r_[freq,f.sum()]
                probs=np.vstack((probs,mix))
        else:
            return last
    return groups[0]


def context_policy(ids,n,policy):
    """Cluster by head/tail phrases, distant neighbours or local co-occurrence.

    history weights the two preceding symbols and 1–2 step neighbours.
    topic also looks at a wider distance, equally in either direction.
    pairing merges similar subtrees from the leaves up.
    """
    freq=np.bincount(ids,minlength=n)[:n].astype(np.float32)
    parts=[]
    def take(x,w):
        x/=np.maximum(1.,x.sum(axis=1,keepdims=True))
        parts.append(x*w)
    for side in (0,1):
        weight=.33 if side and policy=='history' else 1.
        take(counts(ids,n,min(1536,n),1,side),weight)
        if policy=='history':
            take(phrase_counts(ids,n,min(n,2048),side),.9*weight)
            take(counts(ids,n,min(768,n),2,side),.55*weight)
        elif policy=='topic':
            wider=sum(counts(ids,n,min(1536,n),i,side)/np.sqrt(float(i)) for i in (2,3,4,5,7,9))
            take(wider.astype(np.float32),1.6)
        elif policy=='pairing':
            take(counts(ids,n,min(768,n),2,side),.7)
    probs=np.hstack(parts)
    if policy=="pairing":
        return agglomerate(probs,freq)
    x=np.sqrt(probs)
    w=np.maximum(freq,1.)**(.35 if policy=='history' else .18)
    def split(rows):
        size=len(rows)
        if size<3:
            return rows
        half=1<<((size-1).bit_length()-1)
        v=x[rows]
        a=w[rows,None]
        start=v[0]
        axis=start-v[np.argmin(v@start)]
        if size>6:
            y=(v-(v*a).sum(0)/a.sum())*np.sqrt(a)
            for _ in range(7):
                axis=(y@axis)@y
                axis/=max(1.e-9,np.linalg.norm(axis))
        for _ in range(5):
            order=np.argsort(-(v@axis),kind='stable')
            if 2*half!=size and freq[rows[order[:half]]].sum()<freq[rows[order[-half:]]].sum():
                order=order[::-1]
            left,right=order[:half],order[half:]
            l,r=((v[g]*a[g]).sum(0) for g in (left,right))
            axis=l/max(np.linalg.norm(l),1.e-9)-r/max(np.linalg.norm(r),1.e-9)
        l,r=rows[left],rows[right]
        if 2*half==size and freq[l].sum()<freq[r].sum():
            l,r=r,l
        return np.r_[split(l),split(r)]
    return split(np.arange(n))
