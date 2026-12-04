"""GPU kernels vs the NumPy reference: honest, zero-copy, split, compressed, bulk decompress, naive helpers.

Skipped without CuPy/GPU. Synthetic bf16 data only exercises code paths; no result comes from it.
"""

import numpy as np
import pytest

from neumann import codec, ref

cp = pytest.importorskip("cupy")
try:
    from neumann.backend import GPUBackend

    gpu = GPUBackend()
except Exception as e:  # no device / no driver
    pytest.skip(f"no GPU: {e}", allow_module_level=True)

from tests.test_core import bf16_bytes


@pytest.fixture(scope="module")
def x():
    return bf16_bytes(8 * (1 << 20) + 8 * 77)  # ~16 MiB, larger than T4 L2


def _comp(c):
    bufs = [gpu.device(a.nbytes) for a in (c.items, c.cb, c.exc)]
    for b, a in zip(bufs, (c.items, c.cb, c.exc)):
        gpu.upload(b, a)
    return bufs, [bufs[0].addr, bufs[1].addr, bufs[2].addr, c.exc_mask, c.block_shift]


def run(reader, args, nonce, chains, length, stride=1):
    gpu.prepare()
    return gpu.challenge(reader, args, nonce, chains, length, stride)


@pytest.mark.parametrize("chains,length", [(1, 0), (1, 5), (33, 17), (5000, 100)])
def test_raw_device_and_zero_copy(x, chains, length):
    n = x.size // 16
    dev, host = gpu.device(x.nbytes), gpu.host(x.nbytes)
    gpu.upload(dev, x)
    gpu.upload(host, x)
    for nonce in (0, 7, 0xFFFFFFFFFFFFFFFF):
        y_ref, h_ref = ref.challenge(x, nonce, chains, length)
        out = cp.zeros(chains, cp.uint64)
        gpu.prepare()
        assert gpu.challenge("raw", [dev.addr, n], nonce, chains, length, 1, out.data.ptr) == y_ref
        assert np.array_equal(out.get(), h_ref)
        for stride in (1, 32):
            assert run("raw", [host.addr, n], nonce, chains, length, stride) == y_ref
    host.close()


def test_comp_split_decompress(x):
    n = x.size // 16
    c = codec.encode(x, block_shift=10)
    assert c.n_exc > 0
    bufs, cargs = _comp(c)
    dst = gpu.device(x.nbytes)
    gpu.decompress(cargs, n, dst.addr)
    gpu.sync()
    assert np.array_equal(gpu.download(dst), x)
    y_ref, _ = ref.challenge(x, 99, 3000, 64)
    for stride in (1, 32):
        assert run("comp", [*cargs, n], 99, 3000, 64, stride) == y_ref
    for frac in (0.0, 0.5, 0.9):
        nd = int(n * frac)
        dev, host = gpu.device(max(nd * 16, 16)), gpu.host((n - nd) * 16)
        gpu.upload(dev, x[: nd * 16])
        gpu.upload(host, x[nd * 16 :])
        for stride in (1, 32):
            assert run("split", [dev.addr, host.addr, nd, n], 99, 3000, 64, stride) == y_ref
        _, targs = _comp(codec.encode(x[nd * 16 :], block_shift=10))
        assert run("split_comp", [dev.addr, *targs, nd, n], 99, 3000, 64) == y_ref
        host.close()


def test_naive_helpers(x):
    n, C, L = x.size // 16, 1000, 9
    rows = x.reshape(-1, 16)
    h, idx, items = cp.zeros(C, cp.uint64), cp.zeros(C, cp.uint64), cp.zeros(2 * C, cp.uint64)
    grid = ((C + 255) // 256,)
    u = np.uint64
    gpu.fn["k_seed_index"](grid, (256,), (u(5), u(C), u(n), u(h.data.ptr), u(idx.data.ptr)))
    for _ in range(L):
        items.set(rows[idx.get()].reshape(-1).view(np.uint64))
        gpu.fn["k_mix_index"](grid, (256,), (u(C), u(n), u(items.data.ptr), u(h.data.ptr), u(idx.data.ptr)))
    y_ref, h_ref = ref.challenge(x, 5, C, L)
    assert np.array_equal(h.get(), h_ref)
