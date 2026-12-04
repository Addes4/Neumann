"""Lossless bf16 codec with single-read random access, plus a compression-ratio report.

A bf16 value is sign(1) | exponent(8) | mantissa(7). The 8 sign+mantissa bits are close to random, so we keep
them raw. The exponent is highly skewed in real model state, so each block of lines gets a codebook of its 15
most frequent exponents and every value stores a 4-bit code; code 15 means "look it up in the exception
table". A line of V bf16 values (V = line bytes / 2) becomes a 1.5 V-byte record at a fixed offset, so the GPU
decodes any line from one read. kernels.cu (struct Comp) is the GPU/CPU decoder; decode() below is NumPy's.
"""

import lzma
import time
import zlib
from dataclasses import dataclass

import numpy as np

from .ref import fmix64

BLOCK_BYTES_LOG2 = 20  # one codebook per 1 MiB of raw state
ESC = 15


def default_block_shift(item_bytes: int) -> int:
    return BLOCK_BYTES_LOG2 - (item_bytes.bit_length() - 1)


@dataclass
class Compressed:
    items: np.ndarray  # uint8, 1.5 * values-per-line bytes per line
    cb: np.ndarray  # uint8, 16 bytes per block (bytes 0..14 used)
    exc: np.ndarray  # uint64 hash table
    exc_mask: int
    block_shift: int
    n_items: int
    n_exc: int
    item_bytes: int

    @property
    def nbytes(self) -> int:
        return self.items.nbytes + self.cb.nbytes + self.exc.nbytes


def _split(v: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    e = ((v >> 7) & 0xFF).astype(np.uint8)
    sm = (((v >> 8) & 0x80) | (v & 0x7F)).astype(np.uint8)
    return e, sm


def encode(x: np.ndarray, item_bytes: int, block_shift: int | None = None) -> Compressed:
    assert x.dtype == np.uint8 and x.size % item_bytes == 0
    V = item_bytes // 2  # bf16 values per line
    if block_shift is None:
        block_shift = default_block_shift(item_bytes)
    n_items = x.size // item_bytes
    ipb = 1 << block_shift
    n_blocks = (n_items + ipb - 1) // ipb
    items = np.empty((n_items, V + V // 2), np.uint8)
    cb = np.zeros((n_blocks, 16), np.uint8)
    keys, exps = [], []
    v_all = x.view("<u2")
    for b in range(n_blocks):
        lo, hi = b * ipb, min(n_items, (b + 1) * ipb)
        e, sm = _split(v_all[lo * V : hi * V])
        counts = np.bincount(e, minlength=256)
        top = np.argsort(-counts, kind="stable")[:ESC]
        lut = np.full(256, ESC, np.uint8)
        lut[top] = np.arange(ESC, dtype=np.uint8)
        cb[b, :ESC] = top
        codes = lut[e]
        items[lo:hi, :V] = sm.reshape(-1, V)
        c2 = codes.reshape(-1, V)
        items[lo:hi, V:] = c2[:, 0::2] | (c2[:, 1::2] << 4)  # value j -> nibble j (low nibble first)
        esc = np.flatnonzero(codes == ESC)
        if esc.size:
            keys.append(esc.astype(np.uint64) + np.uint64(lo * V))
            exps.append(e[esc])
    keys = np.concatenate(keys) if keys else np.zeros(0, np.uint64)
    exps = np.concatenate(exps) if exps else np.zeros(0, np.uint8)
    exc, mask = _build_table(keys, exps)
    return Compressed(items.reshape(-1), cb.reshape(-1), exc, mask, block_shift, n_items, int(keys.size), item_bytes)


def _build_table(keys: np.ndarray, exps: np.ndarray) -> tuple[np.ndarray, int]:
    """Linear probing without wraparound: each key sits at the first free slot >= its home slot."""
    n = keys.size
    if n == 0:
        return np.full(1, np.iinfo(np.uint64).max, np.uint64), 0
    size = 1 << max(1, int(2 * n - 1).bit_length())  # power of two >= 2n
    mask = size - 1
    home = (fmix64(keys) & np.uint64(mask)).astype(np.int64)
    order = np.argsort(home, kind="stable")
    ar = np.arange(n, dtype=np.int64)
    pos = np.maximum.accumulate(home[order] - ar) + ar
    table = np.full(int(pos[-1]) + 1, np.iinfo(np.uint64).max, np.uint64)
    table[pos] = (keys[order] << np.uint64(8)) | exps[order].astype(np.uint64)
    return table, mask


def decode(c: Compressed) -> np.ndarray:
    """NumPy decoder (verification only)."""
    V = c.item_bytes // 2
    rec = c.items.reshape(c.n_items, V + V // 2)
    sm = rec[:, :V].reshape(-1).astype(np.uint16)
    nib = rec[:, V:]
    codes = np.empty((c.n_items, V), np.uint8)
    codes[:, 0::2], codes[:, 1::2] = nib & 0xF, nib >> 4
    codes = codes.reshape(-1)
    blk = (np.arange(c.n_items * V, dtype=np.int64) // V) >> c.block_shift
    e = c.cb.reshape(-1, 16)[blk, np.minimum(codes, 14)].astype(np.uint16)
    esc = np.flatnonzero(codes == ESC)
    if esc.size:
        t = c.exc[c.exc != np.iinfo(np.uint64).max]
        tk, tv = t >> np.uint64(8), (t & np.uint64(0xFF)).astype(np.uint16)
        o = np.argsort(tk)
        j = np.searchsorted(tk[o], esc.astype(np.uint64))
        assert np.all(tk[o][j] == esc.astype(np.uint64)), "exception missing"
        e[esc] = tv[o][j]
    v = ((sm & 0x80) << 8) | (e << 7) | (sm & 0x7F)
    return v.astype("<u2").view(np.uint8)


# ---------------------------------------------------------------- ratio report


def _sample(x: np.ndarray, nbytes: int, chunk: int = 1 << 20) -> np.ndarray:
    """Evenly spaced 1 MiB chunks from across the whole state (not just its start)."""
    if x.size <= nbytes:
        return x
    k = nbytes // chunk
    starts = np.linspace(0, x.size - chunk, k).astype(np.int64) // 16 * 16
    return np.concatenate([x[s : s + chunk] for s in starts])


def exponent_entropy_bits(x: np.ndarray, block_bytes: int = 1 << BLOCK_BYTES_LOG2) -> float:
    """Mean order-0 entropy of the exponent byte, measured per codebook block (bits per value)."""
    v = x.view("<u2")
    vpb = block_bytes // 2
    total = 0.0
    for lo in range(0, v.size, vpb):
        e, _ = _split(v[lo : lo + vpb])
        p = np.bincount(e, minlength=256) / e.size
        p = p[p > 0]
        total += float(-(p * np.log2(p)).sum()) * e.size
    return total / v.size


def report(x: np.ndarray, comp: Compressed | None, kind: str, sample_mb: int = 32) -> list[dict]:
    raw = int(x.size)
    out = []

    def rec(codec, cbytes, nraw, sample, gpu, notes="", secs=None):
        out.append(
            dict(
                state_kind=kind,
                codec=codec,
                raw_bytes=nraw,
                compressed_bytes=int(cbytes),
                ratio=nraw / cbytes,
                freed_fraction=1 - cbytes / nraw,
                on_sample=sample,
                random_access_on_gpu=gpu,
                seconds=secs,
                notes=notes,
            )
        )

    if comp is not None:
        rec(
            "bf16_exp4_random_access",
            comp.nbytes,
            raw,
            False,
            True,
            f"ours; {comp.n_exc} exception values ({comp.n_exc / (raw / 2):.2e} of values), "
            f"table {comp.exc.nbytes} B, codebooks {comp.cb.nbytes} B",
        )
        h = exponent_entropy_bits(x)
        rec(
            "bf16_exponent_entropy_bound",
            raw * (8 + h) / 16,
            raw,
            False,
            False,
            f"ideal: 8 raw sign+mantissa bits + {h:.3f} bits/exponent (order-0, per block). "
            "Not a codec; what a perfect entropy coder of the exponent alone would reach.",
        )
    s = _sample(x, sample_mb << 20)
    sb = s.tobytes()
    small = sb[: 8 << 20]
    codecs = [("zlib-6", lambda b: zlib.compress(b, 6), sb), ("lzma-6", lambda b: lzma.compress(b, preset=6), small)]
    try:
        import zstandard

        codecs += [
            ("zstd-3", lambda b: zstandard.ZstdCompressor(level=3).compress(b), sb),
            ("zstd-19", lambda b: zstandard.ZstdCompressor(level=19).compress(b), small),
        ]
    except ImportError:
        out.append(dict(state_kind=kind, codec="zstd", skipped="zstandard not installed"))
    try:
        import lz4.frame

        codecs.append(("lz4", lambda b: lz4.frame.compress(b), sb))
    except ImportError:
        out.append(dict(state_kind=kind, codec="lz4", skipped="lz4 not installed"))
    for name, fn, data in codecs:
        t = time.perf_counter()
        n = len(fn(data))
        rec(name, n, len(data), len(data) < raw, False, "generic byte compressor (CPU)", time.perf_counter() - t)
    # Byte-split: separate the exponent and sign+mantissa streams, then zstd. A smart generic compressor.
    try:
        import zstandard

        e, sm = _split(s.view("<u2"))
        z = zstandard.ZstdCompressor(level=3)
        t = time.perf_counter()
        n = len(z.compress(e.tobytes())) + len(z.compress(sm.tobytes()))
        rec("bf16_bytesplit_zstd-3", n, s.size, s.size < raw, False, "exponent / sign+mantissa streams", time.perf_counter() - t)
    except ImportError:
        pass
    return out
