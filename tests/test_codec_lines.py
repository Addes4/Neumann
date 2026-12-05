"""Synthetic format checks only; no model downloads or performance claims."""

import numpy as np
import pytest

from neumann import codec, codec_lines


ITEM_BYTES = [16, 64]


def assert_format(x, item_bytes, block_shift=None):
    compressed = codec_lines.encode(x, item_bytes, block_shift)
    original = codec.encode(np.ascontiguousarray(x), item_bytes, block_shift)
    values_per_line = item_bytes // 2
    record_bytes = values_per_line + values_per_line // 2
    records = compressed.items.reshape(compressed.n_items, record_bytes)
    original_records = original.items.reshape(compressed.n_items, record_bytes)
    original_nibbles = original_records[:, values_per_line:]
    escapes = ((original_nibbles & 0xF) == 15) | ((original_nibbles >> 4) == 15)
    expected_fallback = np.any(escapes, axis=1)
    actual_fallback = (records[:, values_per_line] & 0xF) == 15
    assert np.array_equal(actual_fallback, expected_fallback)
    assert compressed.n_fallback == np.count_nonzero(expected_fallback)
    assert np.array_equal(records[~actual_fallback], original_records[~expected_fallback])
    assert np.array_equal(compressed.cb, original.cb)

    fallback_records = records[actual_fallback]
    indices = np.ascontiguousarray(fallback_records[:, :8]).view("<u8").reshape(-1)
    assert np.array_equal(indices, np.arange(compressed.n_fallback, dtype=np.uint64))
    assert np.all(fallback_records[:, 8:values_per_line] == 0)
    assert np.all(fallback_records[:, values_per_line] == 15)
    assert np.all(fallback_records[:, values_per_line + 1:] == 0)
    expected_raw = x.reshape(compressed.n_items, item_bytes)[expected_fallback].reshape(-1)
    assert np.array_equal(compressed.raw_lines, expected_raw)

    shift = compressed.block_shift
    n_blocks = (compressed.n_items + (1 << shift) - 1) >> shift
    assert compressed.items.nbytes == compressed.n_items * record_bytes
    assert compressed.cb.nbytes == n_blocks * 16
    assert compressed.raw_lines.nbytes == compressed.n_fallback * item_bytes
    assert compressed.nbytes == compressed.items.nbytes + compressed.cb.nbytes + compressed.raw_lines.nbytes
    assert compressed.nbytes == original.items.nbytes + original.cb.nbytes + expected_raw.nbytes
    assert not hasattr(compressed, "exc")
    for array in (compressed.items, compressed.cb, compressed.raw_lines):
        assert array.dtype == np.uint8
        assert array.ndim == 1
        assert array.flags.c_contiguous
        assert not np.shares_memory(array, x)
    decoded = codec_lines.decode(compressed)
    assert decoded.dtype == np.uint8
    assert decoded.shape == x.shape
    assert np.array_equal(decoded, x)
    return compressed, expected_fallback


@pytest.mark.parametrize("item_bytes", ITEM_BYTES)
@pytest.mark.parametrize("shift", [None, 0, 2, 8])
def test_empty(item_bytes, shift):
    compressed, _ = assert_format(np.empty(0, np.uint8), item_bytes, shift)
    assert compressed.n_items == 0
    assert compressed.n_fallback == 0
    assert compressed.nbytes == 0


@pytest.mark.parametrize("item_bytes", ITEM_BYTES)
@pytest.mark.parametrize("shift", [None, 0, 2, 8])
def test_ordinary_special_values_and_incomplete_block(item_bytes, shift):
    # Raw bit patterns avoid float conversions that could canonicalize NaN payloads.
    special = np.array(
        [0x0000, 0x8000, 0x0001, 0x807F, 0x3F80, 0xBF80, 0x7F80, 0xFF80,
         0x7FC1, 0xFFC2, 0x7F81, 0xFF81, 0x7F7F, 0xFF7F],
        dtype="<u2",
    )
    values = np.resize(special, 7 * item_bytes // 2)
    compressed, fallback = assert_format(values.view(np.uint8), item_bytes, shift)
    assert not np.any(fallback)
    assert compressed.n_fallback == 0


@pytest.mark.parametrize("item_bytes", ITEM_BYTES)
@pytest.mark.parametrize("shift", [0, 1, 3, 17])
def test_all_bf16_bit_patterns(item_bytes, shift):
    values = np.arange(65536, dtype="<u2")
    assert_format(values.view(np.uint8), item_bytes, shift)


@pytest.mark.parametrize("item_bytes", ITEM_BYTES)
def test_every_line_falls_back(item_bytes):
    values_per_line = item_bytes // 2
    exponents = np.resize(np.arange(15, dtype=np.uint16), (512, values_per_line))
    # Spread rare exponents so none displaces one of the 15 common exponents.
    exponents[:, 0] = 15 + np.arange(512, dtype=np.uint16) % 241
    values = (exponents.reshape(-1) << 7).astype("<u2")
    compressed, fallback = assert_format(values.view(np.uint8), item_bytes, 9)
    assert np.all(fallback)
    assert compressed.n_fallback == compressed.n_items


@pytest.mark.parametrize("item_bytes", ITEM_BYTES)
@pytest.mark.parametrize("position", ["first", "last", "both"])
def test_first_last_exceptions_and_every_fallback_boundary(item_bytes, position):
    values_per_line = item_bytes // 2
    n_items = 601
    exponents = np.resize(np.arange(15, dtype=np.uint16), (n_items, values_per_line))
    # Alternating raw/ordinary lines exercise both sides of every fallback boundary.
    fallback_lines = np.arange(0, n_items, 2)
    rare_exponents = 15 + np.arange(fallback_lines.size, dtype=np.uint16) % 241
    if position in ("first", "both"):
        exponents[fallback_lines, 0] = rare_exponents
    if position in ("last", "both"):
        exponents[fallback_lines, -1] = rare_exponents
    sign_mantissa = np.arange(exponents.size, dtype=np.uint16).reshape(exponents.shape) & 0xFF
    values = (exponents << 7) | ((sign_mantissa & 0x80) << 8) | (sign_mantissa & 0x7F)
    x = values.astype("<u2").view(np.uint8).reshape(-1)
    compressed, fallback = assert_format(x, item_bytes, 10)
    assert np.array_equal(np.flatnonzero(fallback), fallback_lines)

    # Explicit byte checks cross the uint64 index's first byte carry.
    record_bytes = values_per_line + values_per_line // 2
    records = compressed.items.reshape(n_items, record_bytes)
    for fallback_index, line in enumerate(fallback_lines):
        assert records[line, :8].tobytes() == fallback_index.to_bytes(8, "little")
        start = fallback_index * item_bytes
        assert np.array_equal(compressed.raw_lines[start:start + item_bytes], x[line * item_bytes:(line + 1) * item_bytes])


@pytest.mark.parametrize("item_bytes", ITEM_BYTES)
def test_random_partial_blocks_and_strided_input(item_bytes):
    rng = np.random.default_rng(29)
    storage = rng.integers(0, 256, size=37 * item_bytes * 2, dtype=np.uint8)
    x = storage[::2]
    assert_format(x, item_bytes, 3)


@pytest.mark.parametrize("item_bytes", ITEM_BYTES)
def test_every_escape_position_across_codebook_boundaries(item_bytes):
    values_per_line = item_bytes // 2
    fallback_lines = np.array([0, 15, 16, 31, 32, 46])
    for value_offset in range(values_per_line):
        exponents = np.resize(np.arange(15, dtype=np.uint16), (47, values_per_line))
        exponents[fallback_lines, value_offset] = np.arange(200, 206, dtype=np.uint16)
        values = (exponents << 7).astype("<u2")
        x = values.view(np.uint8).reshape(-1)
        _, fallback = assert_format(x, item_bytes, 4)
        assert np.array_equal(np.flatnonzero(fallback), fallback_lines)


@pytest.mark.parametrize("item_bytes", ITEM_BYTES)
def test_decoder_uses_stored_raw_index(item_bytes):
    rng = np.random.default_rng(31)
    x = rng.integers(0, 256, size=40 * item_bytes, dtype=np.uint8)
    compressed, _ = assert_format(x, item_bytes, 6)
    assert compressed.n_fallback > 1
    values_per_line = item_bytes // 2
    records = compressed.items.reshape(compressed.n_items, values_per_line * 3 // 2)
    fallback = (records[:, values_per_line] & 0xF) == 15
    indices = np.arange(compressed.n_fallback, dtype="<u8")[::-1].copy()
    records[fallback, :8] = indices.view(np.uint8).reshape(-1, 8)
    raw_lines = compressed.raw_lines.reshape(compressed.n_fallback, item_bytes)
    compressed.raw_lines = raw_lines[::-1].copy().reshape(-1)
    assert np.array_equal(codec_lines.decode(compressed), x)


@pytest.mark.parametrize("item_bytes", [0, 8, 32, 128])
def test_unsupported_line_size(item_bytes):
    with pytest.raises(ValueError, match="item_bytes"):
        codec_lines.encode(np.empty(0, np.uint8), item_bytes)


@pytest.mark.parametrize("x", [np.zeros(16, np.uint16), np.zeros((2, 8), np.uint8), np.zeros(15, np.uint8)])
def test_invalid_input(x):
    with pytest.raises(ValueError, match="flat uint8"):
        codec_lines.encode(x, 16)


def test_negative_block_shift():
    with pytest.raises(ValueError, match="nonnegative"):
        codec_lines.encode(np.zeros(16, np.uint8), 16, -1)
