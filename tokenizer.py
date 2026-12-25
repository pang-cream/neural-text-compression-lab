"""Reversible raw-byte and corpus codepoint tokenization."""
import json

VOCAB = 256
PAD_ID = VOCAB


def byte_ids(data: bytearray):
    """Reinterpret a writable byte buffer as token IDs without text decoding."""
    import torch

    if not data:
        return torch.empty(0, dtype=torch.uint8)
    return torch.frombuffer(data, dtype=torch.uint8)


def codepoint_ids(data):
    """Build a corpus vocabulary without normalizing or dropping any input bytes."""
    import numpy as np

    text = data.decode("utf-8", errors="surrogateescape")
    codepoints = np.frombuffer(text.encode("utf-32-le", errors="surrogatepass"), dtype="<u4")
    counts = np.bincount(codepoints)
    alphabet = np.flatnonzero(counts).astype("<u4")
    dtype = "<u2" if alphabet.size <= 2**16 else "<u4"
    lookup = np.empty(len(counts), dtype=dtype)
    lookup[alphabet] = np.arange(alphabet.size, dtype=dtype)
    return alphabet, lookup[codepoints]


def frequency_tokens(raw):
    import numpy as np

    if not raw:
        raise ValueError("The corpus must contain data")
    alphabet, tokens = codepoint_ids(raw)
    # Store frequent codepoints under small IDs. Tie order comes from sorted codepoints.
    order = np.argsort(-np.bincount(tokens, minlength=alphabet.size), kind="stable")
    remap = np.empty(alphabet.size, dtype=tokens.dtype)
    remap[order] = np.arange(alphabet.size, dtype=tokens.dtype)
    return alphabet[order], remap[tokens]


def reorder_tokens(alphabet, tokens, order):
    """Order contains the old frequency ID of every new ID, in new ID order."""
    import numpy as np

    order = np.asarray(order)
    if order.dtype.kind not in "iu" or not np.array_equal(np.sort(order), np.arange(len(alphabet))):
        raise ValueError("Invalid vocabulary permutation")
    inverse = np.empty(len(order), dtype=tokens.dtype)
    inverse[order] = np.arange(len(order), dtype=tokens.dtype)
    return alphabet[order], inverse[tokens]


def decode_codepoints(alphabet, ids):
    """Map corpus IDs back to the original UTF-8 byte sequence."""
    text = alphabet[ids].tobytes().decode("utf-32-le", errors="surrogatepass")
    return text.encode("utf-8", errors="surrogateescape")


if __name__ == "__main__":
    print(json.dumps(dict(type="raw-byte", vocab_size=VOCAB,
                          rule="token id equals byte value", byte_range=[0, VOCAB - 1],
                          training_padding_id=PAD_ID, normalization=None), indent=2))
