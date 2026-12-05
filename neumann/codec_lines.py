"""Isolated NumPy prototype: fixed bf16 records with whole-line raw fallback.

Ordinary records and codebooks use codec.py's layout: V sign+mantissa bytes,
then V/2 packed exponent-code bytes (low nibble first). If any value escapes,
the whole record is zeroed, its first exponent nibble becomes 15, and its first
eight sign+mantissa bytes hold a little-endian uint64 index into raw_lines.
Raw fallback lines are packed in original line order, with no padding.

Only the first exponent nibble is meaningful in a fallback record. Ordinary
records never contain code 15. Both supported line sizes leave eight bytes for
the index without changing the fixed record size.

This is not a GPU decoder or a benchmark method. Encoding temporarily builds
the original codec's exception table; the returned representation retains none
of it. nbytes counts array payloads, not Python objects or encoder peak memory.
It is n_items * (3 * item_bytes // 4) + 16 * n_blocks
+ n_fallback * item_bytes, so frequent fallback can expand the input.
"""

from dataclasses import dataclass

import numpy as np

from . import codec


@dataclass
class CompressedLines:
    items: np.ndarray  # flat uint8, 12 bits per original bf16 value
    cb: np.ndarray  # flat uint8, 16 bytes per codebook block
    raw_lines: np.ndarray  # flat uint8, n_fallback complete original lines
    block_shift: int
    n_items: int
    item_bytes: int
    n_fallback: int

    @property
    def nbytes(self) -> int:
        return self.items.nbytes + self.cb.nbytes + self.raw_lines.nbytes


def encode(x: np.ndarray, item_bytes: int, block_shift: int | None = None) -> CompressedLines:
    """Encode flat uint8 bf16 bytes exactly, including non-finite bit patterns."""
    if item_bytes not in (16, 64):
        raise ValueError("item_bytes must be 16 or 64")
    if x.dtype != np.uint8 or x.ndim != 1 or x.size % item_bytes:
        raise ValueError("x must be a flat uint8 array of complete lines")
    if block_shift is not None and block_shift < 0:
        raise ValueError("block_shift must be nonnegative")
    x = np.ascontiguousarray(x)
    original = codec.encode(x, item_bytes, block_shift)
    values_per_line = item_bytes // 2
    record_bytes = values_per_line + values_per_line // 2
    records = original.items.reshape(original.n_items, record_bytes)
    nibbles = records[:, values_per_line:]
    escapes = ((nibbles & 0xF) == codec.ESC) | ((nibbles >> 4) == codec.ESC)
    fallback = np.any(escapes, axis=1)
    n_fallback = int(np.count_nonzero(fallback))
    raw_lines = x.reshape(original.n_items, item_bytes)[fallback].reshape(-1)

    # Reuse the original fixed records, but retain no reference to its hash table.
    records[fallback] = 0
    indices = np.arange(n_fallback, dtype="<u8")
    records[fallback, :8] = indices.view(np.uint8).reshape(n_fallback, 8)
    records[fallback, values_per_line] = codec.ESC
    return CompressedLines(
        items=original.items,
        cb=original.cb,
        raw_lines=raw_lines,
        block_shift=original.block_shift,
        n_items=original.n_items,
        item_bytes=item_bytes,
        n_fallback=n_fallback,
    )


def decode(compressed: CompressedLines) -> np.ndarray:
    """Verify a valid encoded representation without an exception-table lookup."""
    values_per_line = compressed.item_bytes // 2
    record_bytes = values_per_line + values_per_line // 2
    records = compressed.items.reshape(compressed.n_items, record_bytes)
    fallback = (records[:, values_per_line] & 0xF) == codec.ESC
    ordinary_lines = np.flatnonzero(~fallback)
    ordinary = records[ordinary_lines]
    nibbles = ordinary[:, values_per_line:]
    codes = np.empty((ordinary_lines.size, values_per_line), np.uint8)
    codes[:, 0::2] = nibbles & 0xF
    codes[:, 1::2] = nibbles >> 4
    blocks = ordinary_lines >> compressed.block_shift
    exponents = compressed.cb.reshape(-1, 16)[blocks[:, None], codes].astype(np.uint16)
    sign_mantissa = ordinary[:, :values_per_line].astype(np.uint16)
    values = ((sign_mantissa & 0x80) << 8) | (exponents << 7) | (sign_mantissa & 0x7F)

    output = np.empty((compressed.n_items, compressed.item_bytes), np.uint8)
    output[ordinary_lines] = values.astype("<u2").view(np.uint8)
    index_bytes = np.ascontiguousarray(records[fallback, :8])
    indices = index_bytes.view("<u8").reshape(-1)
    raw_lines = compressed.raw_lines.reshape(compressed.n_fallback, compressed.item_bytes)
    output[fallback] = raw_lines[indices]
    return output.reshape(-1)
