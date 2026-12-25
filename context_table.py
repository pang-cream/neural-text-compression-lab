"""A context-keyed mode estimator. Keys are rebuilt solely from the anchors."""
import ctypes
from pathlib import Path

import numpy as np


def first_occurrences(anchors, count, neighbors, threads):
    library = Path(__file__).resolve().parent / "work" / "build" / "context_index.so"
    function = ctypes.CDLL(str(library)).first_occurrences
    function.argtypes = [np.ctypeslib.ndpointer("<u2", ndim=1, flags="C_CONTIGUOUS"),
                         ctypes.c_size_t, ctypes.c_size_t, ctypes.c_int, ctypes.c_int,
                         np.ctypeslib.ndpointer("<u4", ndim=1, flags="C_CONTIGUOUS")]
    function.restype = ctypes.c_int
    leaders = np.empty(count, dtype="<u4")
    if function(anchors, len(anchors), count, neighbors, threads, leaders):
        raise RuntimeError("Could not build the context index")
    return leaders


def set_modes(labels, contexts, targets):
    """Tie-break in favor of the smallest (highest-frequency) character ID."""
    if not len(targets):
        return
    keys = (contexts.astype(np.uint64) << 16) | targets
    unique, counts = np.unique(keys, return_counts=True)
    context = unique >> 16
    starts = np.flatnonzero(np.r_[True, context[1:] != context[:-1]])
    scores = (counts.astype(np.uint64) << 16) | (65535 - (unique & 65535))
    winners = np.maximum.reduceat(scores, starts)
    labels[context[starts]] = 65535 - (winners & 65535)


def fit_interleaved(targets, leaders, symbols):
    """Only repeated contexts need a mode calculation. Store each label once."""
    repeated = np.flatnonzero(leaders != np.arange(len(leaders), dtype=np.uint32))
    first = np.unique(leaders[repeated])
    positions = np.concatenate((first, repeated))
    labels = targets.copy()
    set_modes(labels, leaders[positions], targets[positions])
    labels[repeated] = symbols
    predicted = labels[leaders]
    stats = dict(entries=len(labels) - repeated.size, singletons=len(labels) - positions.size,
                 shared_positions=positions.size,
                 shared_correct=int(np.count_nonzero(predicted[positions] == targets[positions])))
    return labels, predicted, stats


def context_groups(anchors, count, neighbors, block=64):
    """Group gaps by nearby visible characters within a block, nearest pair first."""
    if not 1 <= neighbors <= 8 or block % 2:
        raise ValueError("Use 1 to 8 neighbors and an even block size")
    if anchors.size < count or anchors.dtype != np.dtype("<u2") or count >= 2**32:
        raise ValueError("The context table needs 16-bit anchors and fewer than 2^32 gaps")
    stride = block // 2
    keys = np.zeros(count, dtype=np.uint64)
    rows = (count + stride - 1) // stride
    padded = np.full(rows * stride, 65535, dtype="<u2")
    padded[:min(anchors.size, padded.size)] = anchors[:padded.size]
    matrix = padded.reshape(rows, stride)
    for depth, offset in enumerate((0, 1, -1, 2, -2, 3, -3, 4)[:neighbors], 1):
        column = np.roll(matrix, -offset, axis=1)
        if offset > 0:
            column[:, -offset:] = 65535
        elif offset < 0:
            column[:, :-offset] = 65535
        keys <<= 16
        keys |= column.ravel()[:count]
        # Replace long prefixes by collision-free ranks before appending more IDs.
        if depth != neighbors and depth >= 4 and depth % 2 == 0:
            _, ranks = np.unique(keys, return_inverse=True)
            keys[:] = ranks
    order = keys.argsort(kind="stable")
    sorted_keys = keys[order]
    start = np.empty(count, dtype=bool)
    start[0] = True
    start[1:] = sorted_keys[1:] != sorted_keys[:-1]
    groups = np.cumsum(start, dtype=np.uint32) - 1
    return order, groups, np.flatnonzero(start)


def fit_labels(targets, order, groups, starts):
    """Fit a majority label to every context, breaking ties by corpus frequency ID."""
    sizes = np.diff(np.append(starts, targets.size))
    repeated = sizes[groups] > 1
    sorted_targets = targets[order]
    labels = sorted_targets[starts].copy()
    set_modes(labels, groups[repeated], sorted_targets[repeated])
    shared_correct = int(np.count_nonzero(labels[groups[repeated]] == sorted_targets[repeated]))
    return labels, dict(entries=int(labels.size), singletons=int(np.count_nonzero(sizes == 1)),
                        shared_positions=int(repeated.sum()), shared_correct=shared_correct)


def predict_labels(labels, order, groups):
    if not labels.size or int(groups[-1]) + 1 != len(labels):
        raise ValueError("Unexpected context table size")
    predictions = np.empty(len(order), dtype=labels.dtype)
    predictions[order] = labels[groups]
    return predictions
