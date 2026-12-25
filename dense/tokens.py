"""A prefix code over a fixed alphabet for frequent and long-tail character IDs."""
import numpy as np


def prefix_encode(ids, symbols):
    if not 256 <= symbols <= 32768 or symbols & (symbols - 1):
        raise ValueError("Use a power-of-two alphabet in [256,32768]")
    direct, shift = (128, 7) if symbols == 256 else (symbols - 64, 8)
    rare = ids >= direct
    if not np.any(rare):
        return np.array(ids, dtype="<u2", copy=True)
    if int(ids.max()) >= direct + 16384:
        raise ValueError("Too many rare characters for this prefix alphabet")
    offsets = np.arange(len(ids)) + np.cumsum(rare) - rare
    result = np.empty(len(ids)+int(rare.sum()), dtype="<u2")
    result[offsets] = ids
    rank = ids[rare] - direct
    result[offsets[rare]] = direct + (rank >> shift)
    result[offsets[rare]+1] = rank & ((1 << shift)-1)
    return result


def prefix_decode(values, symbols, guesses=None):
    values = np.asarray(values, dtype="<u2")
    direct, shift = (128, 7) if symbols == 256 else (symbols - 64, 8)
    first = np.flatnonzero(values >= direct)
    if np.any(values >= symbols) or (len(first) and (
            first[-1]+1 >= len(values) or np.any(values[first+1] >= (1 << shift)))):
        raise ValueError("Invalid prefix code")
    keep = np.ones(len(values), dtype=bool)
    keep[first+1] = False
    result = values.copy()
    result[first] = direct + ((values[first] - direct) << shift) + values[first+1]
    if guesses is None:
        return result[keep]
    # Token predictions are conditioned on true previous tokens. Do not
    # expose the true character's length to the predictor in the UI.
    preview = guesses.astype("<u4")
    preview[preview >= direct] = 0xffffffff
    return result[keep], preview[keep]


def undo_lanes(values, block, lanes=64):
    """Restore arithmetic-order diagnostics to text order, including a partial block."""
    out = np.empty_like(values)
    for a in range(0, len(out), block):
        segment = values[a:a+block]
        k, r = divmod(len(segment), lanes)
        main = segment[:k*lanes].reshape(k, lanes).T
        large = out[a:a+r*(k+1)].reshape(r, k+1)
        large[:, :k] = main[:r]
        large[:, k] = segment[k*lanes:]
        out[a+r*(k+1):a+len(segment)] = main[r:].reshape(-1)
    return out
