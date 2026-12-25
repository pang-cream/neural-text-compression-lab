"""Encoder-only article ordering from shared trigrams and local path reversals.

The permutation is serialized in the same counted index as the pair ordering.
No article knowledge or search code is needed by the decoder.
"""
import ctypes as ct
from pathlib import Path

import numpy as np


def similarities(ids, lengths):
    from scipy import sparse
    if not len(lengths) or sum(map(int,lengths))!=len(ids):
        raise ValueError("Incorrect article boundaries")
    cols=[]
    vals=[]
    offsets=[0]
    n=len(lengths)
    for unit in np.split(ids,np.cumsum(lengths,dtype=np.int64)[:-1]):
        x=unit.astype(np.uint64)
        keys=(x[:-2]<<32)|(x[1:-1]<<16)|x[2:]
        words,freq=np.unique(keys,return_counts=True)
        cols.append(words)
        vals.append(freq.astype(np.float32))
        offsets.append(offsets[-1]+len(words))
    keys=np.concatenate(cols)
    del cols
    weights=np.concatenate(vals)
    del vals
    labels,terms,count=np.unique(keys,return_inverse=True,return_counts=True)
    del labels,keys
    terms=terms.reshape(-1).astype(np.int32)
    keep=(count>1)&(count<=255)
    weights[~keep[terms]]=0
    term=sparse.csr_matrix((weights,terms,np.array(offsets,dtype=np.int32)),shape=(n,len(count)))
    term.eliminate_zeros()
    term=term[:,keep].tocsr()
    freq=count[keep]
    idf=np.log((n+1)/(1+freq)).astype(np.float32)
    term.data**=.38
    term.data*=idf[term.indices]
    norm=np.sqrt(np.asarray(term.multiply(term).sum(axis=1)).ravel())
    scale=(norm+.24*np.median(norm)).clip(min=1.e-5)**(-1.)
    term=term.multiply(scale[:,None]).tocsr()
    reverse=term.T.tocsr()
    scores=np.empty((n,n),dtype=np.float32)
    for start in range(0,n,512):
        scores[start:start+512]=(term[start:start+512]@reverse).toarray()
    np.fill_diagonal(scores,0)
    return scores


def cluster(ids,lengths):
    n=len(lengths)
    if not 1<=n<=65535:
        raise ValueError("Article index length is outside its 16-bit range")
    if n==1:
        return np.zeros(1,dtype="<u2")
    lengths=np.ascontiguousarray(lengths,dtype="<u4")
    scores=similarities(ids,lengths)
    out=np.empty(n,dtype="<u2")
    lib=ct.CDLL(str(Path(__file__).resolve().parents[1]/"work/build/route.so"))
    solve=lib.reorder
    solve.argtypes=(ct.c_int,ct.c_void_p,ct.c_void_p,ct.c_void_p)
    solve.restype=ct.c_int
    changes=solve(n,scores.ctypes.data,lengths.ctypes.data,out.ctypes.data)
    if changes<0 or not np.array_equal(np.sort(out),np.arange(n)):
        raise ValueError("Unable to create a reversible article order")
    return out
