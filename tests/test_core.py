"""Reference vs compiled kernels (CPU build of kernels.cu), codec round trip, mask. Both line sizes.

Synthetic bf16 data is used here only to test code paths; no result comes from it.
"""

import numpy as np
import pytest

from neumann import codec, ref
from neumann.backend import CPUBackend

ITEMS = [16, 64]


def bf16_bytes(n_values: int, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    f = (rng.standard_normal(n_values) * 0.02).astype(np.float32)
    f[rng.integers(0, n_values, 50)] *= 1e4  # some outliers -> exceptions
    f[rng.integers(0, n_values, 50)] = 0.0
    v = (f.view(np.uint32) >> 16).astype(np.uint16)  # truncate to bf16
    return v.view(np.uint8)


@pytest.fixture(scope="module", params=ITEMS)
def cpu(request):
    return CPUBackend(request.param)


@pytest.fixture(scope="module")
def x():
    return bf16_bytes(32 * 5000 + 32 * 37)  # multiple of 64 bytes, not of a codebook block


def test_fmix64_mix32_known_values():
    assert int(ref.fmix64(np.array([1], np.uint64))[0]) == 0xB456BCFC34C2CB2C
    assert int(ref.mix32(np.array([1], np.uint32))[0]) == 0x514E28B7  # MurmurHash3 fmix32(1)


@pytest.mark.parametrize("chains,length", [(1, 0), (1, 1), (7, 13), (300, 64)])
def test_raw_matches_reference(cpu, x, chains, length):
    ib = cpu.item_bytes
    buf = cpu.device(x.nbytes)
    cpu.upload(buf, x)
    n = x.size // ib
    for nonce in (0, 1, 0xDEADBEEFCAFEF00D):
        y_ref, h_ref = ref.challenge(x, nonce, chains, length, ib)
        out = np.zeros(chains, np.uint64)
        assert cpu.challenge("raw", [buf.addr, n], nonce, chains, length, out=out.ctypes.data) == y_ref
        assert np.array_equal(out, h_ref)


@pytest.mark.parametrize("ib", ITEMS)
def test_codec_roundtrip(x, ib):
    for shift in (2, 6, 14):
        c = codec.encode(x, ib, block_shift=shift)
        assert c.n_exc > 0 or shift < 6
        assert np.array_equal(codec.decode(c), x)
        assert c.nbytes < x.nbytes or shift < 6


def _comp_args(cpu, c):
    bufs = [cpu.device(a.nbytes) for a in (c.items, c.cb, c.exc)]
    for b, a in zip(bufs, (c.items, c.cb, c.exc)):
        cpu.upload(b, a)
    return bufs, [bufs[0].addr, bufs[1].addr, bufs[2].addr, c.exc_mask, c.block_shift]


def test_comp_and_split_match_reference(cpu, x):
    ib = cpu.item_bytes
    n = x.size // ib
    c = codec.encode(x, ib, block_shift=4)
    bufs, cargs = _comp_args(cpu, c)
    dst = cpu.device(x.nbytes)
    cpu.decompress(cargs, n, dst.addr)
    assert np.array_equal(dst.view, x)
    y_ref, _ = ref.challenge(x, 42, 64, 50, ib)
    assert cpu.challenge("comp", [*cargs, n], 42, 64, 50) == y_ref
    for frac in (0.0, 0.3, 1.0):
        nd = int(n * frac)
        dev, host = cpu.device(max(nd * ib, 16)), cpu.device(max((n - nd) * ib, 16))
        cpu.upload(dev, x[: nd * ib])
        cpu.upload(host, x[nd * ib :])
        assert cpu.challenge("split", [dev.addr, host.addr, nd, n], 42, 64, 50) == y_ref
        tail = codec.encode(x[nd * ib :] if nd < n else x[:ib], ib, block_shift=3)
        tb, targs = _comp_args(cpu, tail)
        assert cpu.challenge("split_comp", [dev.addr, *targs, nd, n], 42, 64, 50) == y_ref


def test_mask_reference_properties():
    # word index wraps mod 2^32, chunking does not change the mask
    a = ref.mask_words(2**32 - 3, 6, 7, 4)
    b = np.concatenate([ref.mask_words(2**32 - 3, 3, 7, 4), ref.mask_words(0, 3, 7, 4)])
    assert np.array_equal(a, b)
    x = bf16_bytes(4096)
    assert np.array_equal(ref.apply_mask(x, 9, 3, chunk_words=100), ref.apply_mask(x, 9, 3))
    assert np.array_equal(ref.apply_mask(ref.apply_mask(x, 9, 3), 9, 3), x)


@pytest.mark.parametrize("rounds", [1, 4, 16])
def test_mask_and_masked_comp(cpu, x, rounds):
    ib, seed = cpu.item_bytes, 0x5EED
    n = x.size // ib
    xm_ref = ref.apply_mask(x, seed, rounds)
    xm = cpu.device(x.nbytes)
    cpu.upload(xm, x)
    cpu.mask_apply(xm.addr, x.size // 4, seed, rounds)
    assert np.array_equal(xm.view, xm_ref)
    y_ref, _ = ref.challenge(xm_ref, 77, 50, 40, ib)
    assert cpu.challenge("raw", [xm.addr, n], 77, 50, 40) == y_ref
    c = codec.encode(x, ib, block_shift=4)  # cheater: raw state compressed + seed
    cb_, cargs = _comp_args(cpu, c)
    assert cpu.challenge("comp_masked", [*cargs, seed, rounds, n], 77, 50, 40) == y_ref


def test_comp_host_and_chain_offset(cpu, x):
    """Compressed head + host tail; CPU chains [c0, C) XOR chains [0, c0) == all chains (hybrid split)."""
    ib = cpu.item_bytes
    n = x.size // ib
    nd = n // 3
    hb, hargs = _comp_args(cpu, codec.encode(x[: nd * ib], ib, block_shift=4))
    host = cpu.device((n - nd) * ib)
    cpu.upload(host, x[nd * ib :])
    y_ref, _ = ref.challenge(x, 3, 100, 20, ib)
    assert cpu.challenge("comp_host", [*hargs, host.addr, nd, n], 3, 100, 20) == y_ref
    buf = cpu.device(x.nbytes)
    cpu.upload(buf, x)
    for c0 in (0, 1, 37, 100):
        a = cpu.challenge("raw", [buf.addr, n], 3, c0, 20) if c0 else 0
        b = cpu.challenge("raw", [buf.addr, n], 3, 100, 20, first=c0)
        assert a ^ b == y_ref
