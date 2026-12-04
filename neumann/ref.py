"""Independent NumPy reference for the challenge f. This is the spec; kernels.cu must match it bit for bit.

x is the state as raw bytes (uint8, length a multiple of 16), viewed as n_items items of two little-endian u64.
"""

import numpy as np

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


def challenge(x: np.ndarray, nonce: int, chains: int, length: int) -> tuple[int, np.ndarray]:
    """Return (y, per-chain h). All chains advance together; that is fine for a reference."""
    assert x.dtype == np.uint8 and x.size % 16 == 0
    words = x.view("<u8")
    n_items = np.uint64(words.size // 2)
    assert int(n_items) < 2**32, "index rule needs n_items < 2^32 (state < 64 GiB)"
    c = np.arange(chains, dtype=np.uint64)
    with np.errstate(over="ignore"):
        h = fmix64(np.uint64(nonce) ^ fmix64((c + np.uint64(1)) * PHI))
        for _ in range(length):
            i = ((h >> S32) * n_items) >> S32
            h = fmix64(fmix64(h ^ words[2 * i]) ^ words[2 * i + 1])
    return int(np.bitwise_xor.reduce(h)) if chains else 0, h
