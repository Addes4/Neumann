"""Reference vs compiled kernels (CPU build of kernels.cu), and codec round trip.

Synthetic bf16 data is used here only to test code paths; no result comes from it.
"""

import numpy as np
import pytest

from neumann import codec, ref
from neumann.backend import CPUBackend


def bf16_bytes(n_values: int, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    f = (rng.standard_normal(n_values) * 0.02).astype(np.float32)
    f[rng.integers(0, n_values, 50)] *= 1e4  # some outliers -> exceptions
    f[rng.integers(0, n_values, 50)] = 0.0
    v = (f.view(np.uint32) >> 16).astype(np.uint16)  # truncate to bf16
    return v.view(np.uint8)


@pytest.fixture(scope="module")
def cpu():
    return CPUBackend()


@pytest.fixture(scope="module")
def x():
    return bf16_bytes(8 * 5000 + 8 * 37)  # not a multiple of the codebook block


def test_fmix64_known_values():
    # MurmurHash3 fmix64 test vectors
    assert int(ref.fmix64(np.array([0], np.uint64))[0]) == 0
    k = np.array([1], np.uint64)
    assert int(ref.fmix64(k)[0]) == 0xB456BCFC34C2CB2C


@pytest.mark.parametrize("chains,length", [(1, 0), (1, 1), (7, 13), (300, 64)])
def test_raw_matches_reference(cpu, x, chains, length):
    buf = cpu.device(x.nbytes)
    cpu.upload(buf, x)
    n = x.size // 16
    for nonce in (0, 1, 0xDEADBEEFCAFEF00D):
        y_ref, h_ref = ref.challenge(x, nonce, chains, length)
        out = np.zeros(chains, np.uint64)
        y = cpu.challenge("raw", [buf.addr, n], nonce, chains, length, out=out.ctypes.data)
        assert y == y_ref
        assert np.array_equal(out, h_ref)


def test_codec_roundtrip(x):
    for shift in (4, 8, 16):
        c = codec.encode(x, block_shift=shift)
        assert c.n_exc > 0 or shift < 8
        assert np.array_equal(codec.decode(c), x)
        assert c.nbytes < x.nbytes


def _comp_args(cpu, c):
    bufs = [cpu.device(a.nbytes) for a in (c.items, c.cb, c.exc)]
    for b, a in zip(bufs, (c.items, c.cb, c.exc)):
        cpu.upload(b, a)
    return bufs, [bufs[0].addr, bufs[1].addr, bufs[2].addr, c.exc_mask, c.block_shift]


def test_comp_and_split_match_reference(cpu, x):
    n = x.size // 16
    c = codec.encode(x, block_shift=6)
    bufs, cargs = _comp_args(cpu, c)
    dst = cpu.device(x.nbytes)
    cpu.decompress(cargs, n, dst.addr)
    assert np.array_equal(dst.view, x)
    y_ref, _ = ref.challenge(x, 42, 64, 50)
    assert cpu.challenge("comp", [*cargs, n], 42, 64, 50) == y_ref
    for frac in (0.0, 0.3, 1.0):
        nd = int(n * frac)
        dev, host = cpu.device(max(nd * 16, 16)), cpu.device(max((n - nd) * 16, 16))
        cpu.upload(dev, x[: nd * 16])
        cpu.upload(host, x[nd * 16 :])
        assert cpu.challenge("split", [dev.addr, host.addr, nd, n], 42, 64, 50) == y_ref
        tail = codec.encode(x[nd * 16 :], block_shift=5) if nd < n else codec.encode(x[:16], block_shift=5)
        _, targs = _comp_args(cpu, tail)
        assert cpu.challenge("split_comp", [dev.addr, *targs, nd, n], 42, 64, 50) == y_ref
