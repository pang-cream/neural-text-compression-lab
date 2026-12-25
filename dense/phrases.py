"""A corpus-built, reversible phrase vocabulary with batched adjacent-pair merges."""
import lzma
import struct

import numpy as np

from dense.permutation import binary_order


def learn(ids, alphabet, limit, symbols, policy="count", cluster=False):
    if not 1 <= alphabet <= 65535 or not 1 <= limit <= 8192 or alphabet+limit > 65535:
        raise ValueError("Phrase vocabulary too large")
    if int(ids.max())>=alphabet:
        raise ValueError("Base token outside alphabet")
    current = ids.copy()
    rules = []
    lengths = np.ones(alphabet+limit,dtype=np.int32)
    while len(rules)<limit and len(current)>1:
        n = alphabet+len(rules)
        keys = current[:-1].astype(np.uint32)
        keys <<= 16
        keys |= current[1:]
        pairs, frequencies = np.unique(keys,return_counts=True)
        del keys
        left, right = (pairs>>16).astype(np.int32), (pairs&65535).astype(np.int32)
        ok = np.flatnonzero((frequencies>=8) & (lengths[left]+lengths[right]<=32))
        if not len(ok):
            break
        scores = frequencies[ok].astype(np.float64)
        if policy=="pmi":
            counts = np.bincount(current,minlength=n).astype(np.float64)
            ratio = scores*len(current)/(counts[left[ok]]*counts[right[ok]])
            scores *= np.maximum(.2,np.log2(ratio))
        # Recompute neighboring counts after each group. This is a batched
        # variant, so it need not reproduce the order of serial BPE merges.
        step = min(len(ok),limit-len(rules), max(128,min(512,limit//6)))
        chosen = ok[np.argsort(-scores,kind="stable")[:step]]
        a, b = left[chosen],right[chosen]
        rules.extend(zip(a,b))
        lengths[n:n+step] = lengths[a]+lengths[b]
        table = np.zeros((n,n),dtype="<u2")
        table[a,b]=np.arange(n,n+step,dtype="<u2")
        matches = table[current[:-1],current[1:]]
        del table
        at = np.flatnonzero(matches)
        if not len(at):
            break
        # Suppress any hit immediately following a hit. Adjacent overlaps
        # can be reconsidered on the next pass.
        at = at[np.r_[True,np.diff(at)>1]]
        keep = np.ones(len(current),dtype=bool)
        current[at]=matches[at]
        keep[at+1]=False
        current=current[keep]
    total=alphabet+len(rules)
    order=np.argsort(-np.bincount(current,minlength=total),kind="stable").astype("<u2")
    inverse=np.empty(total,dtype="<u2")
    inverse[order]=np.arange(total,dtype="<u2")
    coded=inverse[current]
    if cluster:
        n=min(total,symbols-(128 if symbols==256 else 64))
        permutation=np.arange(total,dtype="<u2")
        permutation[:n]=binary_order(coded,n,"cluster")
        order = order[permutation]
        inverse[permutation]=np.arange(total,dtype="<u2")
        coded=inverse[coded]
    dictionary=(struct.pack("<HH",alphabet,len(rules))+np.asarray(rules,dtype="<u2").tobytes()
                +order.tobytes())
    return coded,lzma.compress(dictionary)


def expand(codes,dictionary,expected):
    raw=lzma.decompress(dictionary)
    alphabet,count=struct.unpack_from("<HH",raw)
    total=alphabet+count
    if (not alphabet or total>65535 or len(raw)!=4+4*count+2*total
            or int(codes.max())>=total or len(codes)>expected):
        raise ValueError("Invalid phrase dictionary or ID")
    rules=np.frombuffer(raw,"<u2",count=2*count,offset=4).reshape(-1,2)
    order=np.frombuffer(raw,"<u2",count=total,offset=4+4*count)
    if not np.array_equal(np.sort(order),np.arange(total)):
        raise ValueError("Invalid phrase order")
    cur=order[codes]
    # The encoder caps phrases at 32 characters. This also limits work on
    # malformed self-references, independently of the final SHA-256.
    for _ in range(32):
        new=cur>=alphabet
        idx=np.flatnonzero(new)
        if not len(idx):
            break
        if len(idx)+len(cur)>expected:
            raise ValueError("Excess phrase expansion")
        offsets=np.arange(len(cur),dtype=np.int64)+np.cumsum(new)-new
        out=np.empty(len(cur)+len(idx),dtype="<u2")
        out[offsets]=cur
        links=rules[cur[idx]-alphabet]
        if np.any(links>=cur[idx,None]):
            raise ValueError("Cycle in phrase dictionary")
        out[offsets[idx]]=links[:,0]
        out[offsets[idx]+1]=links[:,1]
        cur=out
    if len(cur)!=expected or int(cur.max())>=alphabet:
        raise ValueError("Wrong phrase expansion length")
    return cur


def predicted_words(codes,guesses,dictionary,expected):
    """Map each token forecast to the start of its true phrase, retaining length errors."""
    raw=lzma.decompress(dictionary)
    alphabet,count=struct.unpack_from("<HH",raw)
    rules=np.frombuffer(raw,"<u2",count=2*count,offset=4).reshape(-1,2)
    order=np.frombuffer(raw,"<u2",offset=4+4*count)
    words=[(x,) for x in range(alphabet)]
    for a,b in rules:
        if a>=len(words) or b>=len(words) or len(words[a])+len(words[b])>32:
            raise ValueError("Invalid phrase expansion")
        words.append(words[a]+words[b])
    words=[words[i] for i in order]
    lengths=np.asarray(list(map(len,words)),dtype=np.int32)
    lengths=lengths[codes]
    starts=np.cumsum(lengths,dtype=np.int64)-lengths
    timeline=np.full(expected,-1,dtype=np.int32)
    timeline[starts]=np.where(guesses>=len(words),len(words),guesses)
    return timeline,words
