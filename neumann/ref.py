"""Independent NumPy reference for the challenge f and the state mask. This is the spec; kernels.cu must match
it bit for bit.

x is the state as raw bytes (uint8, length a multiple of the line size), viewed as n_items lines of
item_bytes // 8 little-endian u64 words (default 64-byte lines = 16 x 32-bit words).
"""

import numpy as np

ITEM_BYTES = 64

M1 = np.uint64(0xFF51AFD7ED558CCD)
M2 = np.uint64(0xC4CEB9FE1A85EC53)
PHI = np.uint64(0x9E3779B97F4A7C15)
S33 = np.uint64(33)
S32 = np.uint64(32)


def fmix64(k: np.ndarray) -> np.ndarray:
    """MurmurHash3 64-bit finalizer, elementwise on uint64 (wraps mod 2^64)."""
    with np.errstate(over="ignore"):
        k = k ^ (k >> S33)
        k = k * M1
        k = k ^ (k >> S33)
        k = k * M2
        k = k ^ (k >> S33)
    return k


def mix32(h: np.ndarray) -> np.ndarray:
    """MurmurHash3 32-bit finalizer, elementwise on uint32."""
    with np.errstate(over="ignore"):
        h = h ^ (h >> np.uint32(16))
        h = h * np.uint32(0x85EBCA6B)
        h = h ^ (h >> np.uint32(13))
        h = h * np.uint32(0xC2B2AE35)
        h = h ^ (h >> np.uint32(16))
    return h


def mask_words(start: int, count: int, seed: int, rounds: int) -> np.ndarray:
    """Mask for 32-bit words [start, start+count): m = mix32((g & 0xFFFFFFFF) ^ seed), then
    m = mix32(m ^ r) for r = 1..rounds-1 (PRD addendum v2, C.1; g = line * 16 + word for 64-byte lines)."""
    g = (np.arange(start, start + count, dtype=np.uint64) & np.uint64(0xFFFFFFFF)).astype(np.uint32)
    m = mix32(g ^ np.uint32(seed))
    for r in range(1, rounds):
        m = mix32(m ^ np.uint32(r))
    return m


def apply_mask(x: np.ndarray, seed: int, rounds: int, chunk_words: int = 1 << 24) -> np.ndarray:
    """Return x XOR mask (a new array). Chunked so temporaries stay small for multi-GB states."""
    assert x.size % 4 == 0
    out = np.empty_like(x)
    w, o = x.view("<u4"), out.view("<u4")
    for s in range(0, w.size, chunk_words):
        n = min(chunk_words, w.size - s)
        o[s : s + n] = w[s : s + n] ^ mask_words(s, n, seed, rounds)
    return out


def index(h: np.ndarray, n: np.uint64) -> np.ndarray:
    """floor(h * n / 2^64) for n < 2^32, without 128-bit integers: split h into 32-bit halves."""
    with np.errstate(over="ignore"):
        return ((h >> S32) * n + (((h & np.uint64(0xFFFFFFFF)) * n) >> S32)) >> S32


def challenge(x: np.ndarray, nonce: int, chains: int, length: int, item_bytes: int = ITEM_BYTES):
    """Return (y, per-chain h). All chains advance together; that is fine for a reference."""
    assert x.dtype == np.uint8 and x.size % item_bytes == 0 and item_bytes % 16 == 0
    k = item_bytes // 8
    words = x.view("<u8").reshape(-1, k)
    n_items = np.uint64(words.shape[0])
    assert int(n_items) < 2**32, "index rule needs n_items < 2^32"
    c = np.arange(chains, dtype=np.uint64)
    with np.errstate(over="ignore"):
        h = fmix64(np.uint64(nonce) ^ fmix64((c + np.uint64(1)) * PHI))
        for _ in range(length):
            line = words[index(h, n_items)]
            for j in range(k):
                h = fmix64(h ^ line[:, j])
    return (int(np.bitwise_xor.reduce(h)) if chains else 0), h
