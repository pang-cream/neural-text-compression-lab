"""Character-aligned previews for contextual and bridge codecs."""
import numpy as np


def edits_for_sample(original, predicted):
    # Exact Levenshtein counts on the short preview, indexed by character ID.
    previous = [(j, 0, j, 0) for j in range(len(predicted) + 1)]
    for i, actual in enumerate(original, 1):
        current = [(i, i, 0, 0)]
        for j, guess in enumerate(predicted, 1):
            diag, missing, added, substitutions = previous[j - 1]
            mismatch = int(actual != guess)
            replace = (diag + mismatch, missing, added, substitutions + mismatch)
            cost, missing, added, substitutions = previous[j]
            delete = (cost + 1, missing + 1, added, substitutions)
            cost, missing, added, substitutions = current[j - 1]
            insert = (cost + 1, missing, added + 1, substitutions)
            current.append(min(replace, delete, insert))
        previous = current
    _, missing, added, substituted = previous[-1]
    return dict(aligned_missing=missing, aligned_inserted=added, aligned_substituted=substituted)


def sample_text(alphabet, true_ids, predicted, count, include_errors=False):
    rows = []
    width = min(120, len(true_ids))
    last = len(true_ids) - width
    focused = set()
    if include_errors and count >= 2:
        errors = np.flatnonzero(true_ids != predicted)
        if len(errors):
            chosen = np.linspace(0, len(errors)-1, min(count // 2, len(errors)), dtype=np.int64)
            focused = set(np.clip(errors[chosen] - width // 2, 0, last).tolist())
    offsets = set(np.linspace(0, last, count - len(focused), dtype=np.int64).tolist()) | focused
    if focused and len(offsets) < count:
        for offset in np.linspace(0, last, count * 2, dtype=np.int64):
            offsets.add(int(offset))
            if len(offsets) == count:
                break
    for offset in sorted(offsets):
        span = predicted[offset:offset + width]
        actual = true_ids[offset:offset + width]
        visible_ids = span[span >= 0]
        restored = alphabet[actual].tobytes().decode("utf-32-le", "replace")
        visible = alphabet[visible_ids].tobytes().decode("utf-32-le", "replace")
        rows.append(dict(token_offset=int(offset), size=width, restored=restored,
                         predicted=visible, recorded_gaps=int(np.count_nonzero(span < 0)),
                         **edits_for_sample(actual, visible_ids)))
        if include_errors:
            rows[-1]["selection"] = "error" if offset in focused else "uniform"
    return rows
