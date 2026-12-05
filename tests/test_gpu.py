"""GPU kernels vs the NumPy reference, for both line sizes: honest, zero-copy, split, compressed, compressed +
host tail, masked state, per-read mask regeneration, bulk decompress, naive helpers, hybrid GPU+CPU split.

Skipped without CuPy/GPU. Synthetic bf16 data only exercises code paths; no result comes from it.
"""

import os

import numpy as np
import pytest

from neumann import codec, ref

require_gpu = os.environ.get("NEUMANN_REQUIRE_GPU") == "1"
if require_gpu:
    import cupy as cp
else:
    cp = pytest.importorskip("cupy")

from neumann.backend import CPUBackend, GPUBackend

try:
    device_count = cp.cuda.runtime.getDeviceCount()
except cp.cuda.runtime.CUDARuntimeError as error:
    if require_gpu or error.status not in (35, 100):
        raise
    pytest.skip(f"no GPU/driver: {error}", allow_module_level=True)
if device_count == 0:
    if require_gpu:
        raise RuntimeError("GPU smoke requires a CUDA device")
    pytest.skip("no GPU", allow_module_level=True)

# Compilation failures must fail the suite, not turn the GPU tests into a skip.
GPUS = {ib: GPUBackend(ib) for ib in (16, 64)}

from tests.test_core import bf16_bytes


@pytest.fixture(scope="module", params=[16, 64])
def gpu(request):
    return GPUS[request.param]


@pytest.fixture(scope="module")
def x():
    return bf16_bytes(8 * (1 << 20) + 32 * 77)  # ~16 MiB, larger than T4 L2


def _comp(gpu, c):
    bufs = [gpu.device(a.nbytes) for a in (c.items, c.cb, c.exc)]
    for b, a in zip(bufs, (c.items, c.cb, c.exc)):
        gpu.upload(b, a)
    return bufs, [bufs[0].addr, bufs[1].addr, bufs[2].addr, c.exc_mask, c.block_shift]


def run(gpu, reader, args, nonce, chains, length, stride=1):
    gpu.prepare()
    return gpu.challenge(reader, args, nonce, chains, length, stride)


@pytest.mark.parametrize("chains,length", [(1, 0), (1, 5), (33, 17), (5000, 100)])
def test_raw_device_and_zero_copy(gpu, x, chains, length):
    ib = gpu.item_bytes
    n = x.size // ib
    dev, host = gpu.device(x.nbytes), gpu.host(x.nbytes)
    gpu.upload(dev, x)
    gpu.upload(host, x)
    for nonce in (0, 7, 0xFFFFFFFFFFFFFFFF):
        y_ref, h_ref = ref.challenge(x, nonce, chains, length, ib)
        out = cp.zeros(chains, cp.uint64)
        gpu.prepare()
        assert gpu.challenge("raw", [dev.addr, n], nonce, chains, length, 1, out.data.ptr) == y_ref
        assert np.array_equal(out.get(), h_ref)
        for stride in (1, 32) + ((4,) if ib == 64 else ()):
            assert run(gpu, "raw", [host.addr, n], nonce, chains, length, stride) == y_ref
        if ib == 64:
            assert run(gpu, "raw", [dev.addr, n], nonce, chains, length, 4) == y_ref
    host.close()


def test_comp_split_decompress(gpu, x):
    ib = gpu.item_bytes
    n = x.size // ib
    c = codec.encode(x, ib, block_shift=8)
    assert c.n_exc > 0
    bufs, cargs = _comp(gpu, c)
    dst = gpu.device(x.nbytes)
    gpu.decompress(cargs, n, dst.addr)
    gpu.sync()
    assert np.array_equal(gpu.download(dst), x)
    y_ref, _ = ref.challenge(x, 99, 3000, 64, ib)
    for stride in (1, 32) + ((4,) if ib == 64 else ()):
        assert run(gpu, "comp", [*cargs, n], 99, 3000, 64, stride) == y_ref
    for frac in (0.0, 0.5, 0.9):
        nd = int(n * frac)
        dev, host = gpu.device(max(nd * ib, 16)), gpu.host((n - nd) * ib)
        gpu.upload(dev, x[: nd * ib])
        gpu.upload(host, x[nd * ib :])
        for stride in (1, 32) + ((4,) if ib == 64 else ()):
            assert run(gpu, "split", [dev.addr, host.addr, nd, n], 99, 3000, 64, stride) == y_ref
        tb, targs = _comp(gpu, codec.encode(x[nd * ib :], ib, block_shift=8))
        assert run(gpu, "split_comp", [dev.addr, *targs, nd, n], 99, 3000, 64) == y_ref
        if nd:  # compressed head on the GPU + zero-copy host tail
            hb, hargs = _comp(gpu, codec.encode(x[: nd * ib], ib, block_shift=8))
            assert run(gpu, "comp_host", [*hargs, host.addr, nd, n], 99, 3000, 64) == y_ref
        host.close()


@pytest.mark.parametrize("rounds", [1, 4, 64])
def test_mask_kernels(gpu, x, rounds):
    ib, seed = gpu.item_bytes, 0x5EED1234
    n, nw = x.size // ib, x.size // 4
    xm_ref = ref.apply_mask(x, seed, rounds)
    d = gpu.device(x.nbytes)
    gpu.upload(d, x)
    gpu.mask_apply(d.addr, nw, seed, rounds)
    gpu.sync()
    assert np.array_equal(gpu.download(d), xm_ref)
    y_ref, _ = ref.challenge(xm_ref, 5, 2000, 40, ib)
    assert run(gpu, "raw", [d.addr, n], 5, 2000, 40) == y_ref
    cb_, cargs = _comp(gpu, codec.encode(x, ib, block_shift=8))  # cheater: raw compressed + seed
    assert run(gpu, "comp_masked", [*cargs, seed, rounds, n], 5, 2000, 40) == y_ref
    if ib == 64:
        assert run(gpu, "comp_masked", [*cargs, seed, rounds, n], 5, 2000, 40, 4) == y_ref
    acc = np.bitwise_xor.reduce(ref.mask_words(0, nw, seed, rounds))
    assert gpu.mask_gen(nw, seed, rounds) == int(acc)
    gpu.mask_stream(d.addr, nw, seed, rounds)  # runs; value is a reduction, not checked


def test_hybrid_split_and_gather(gpu, x):
    ib = gpu.item_bytes
    n, C, L = x.size // ib, 4000, 30
    cpu = CPUBackend(ib)
    xh = cpu.device(x.nbytes)
    cpu.upload(xh, x)
    d = gpu.device(x.nbytes)
    gpu.upload(d, x)
    y_ref, _ = ref.challenge(x, 11, C, L, ib)
    for cg in (0, 1, 1234, C):
        gpu.prepare()
        if cg:
            gpu.launch("raw", [d.addr, n], 11, cg, L)
        y = cpu.challenge("raw", [xh.addr, n], 11, C, L, first=cg) ^ (gpu.result() if cg else 0)
        assert y == y_ref
    gpu.prepare()
    gpu.gather(d.addr, n, 3, C, L)  # calibration kernel runs


def test_naive_helpers(gpu, x):
    ib = gpu.item_bytes
    n, C, L = x.size // ib, 1000, 9
    rows = x.reshape(-1, ib)
    k = ib // 8
    h, idx, items = cp.zeros(C, cp.uint64), cp.zeros(C, cp.uint64), cp.zeros(k * C, cp.uint64)
    grid = ((C + 255) // 256,)
    u = np.uint64
    gpu.fn["k_seed_index"](grid, (256,), (u(5), u(C), u(n), u(h.data.ptr), u(idx.data.ptr)))
    for _ in range(L):
        items.set(rows[idx.get()].reshape(-1).view(np.uint64))
        gpu.fn["k_mix_index"](grid, (256,), (u(C), u(n), u(items.data.ptr), u(h.data.ptr), u(idx.data.ptr)))
    _, h_ref = ref.challenge(x, 5, C, L, ib)
    assert np.array_equal(h.get(), h_ref)


@pytest.mark.parametrize("chains", [1, 7, 33])
@pytest.mark.parametrize("rounds", [0, 4, 64])
def test_cooperative_decode_partial_warps(gpu, x, chains, rounds):
    if gpu.item_bytes != 64:
        pytest.skip("cooperative decode uses 64-byte lines")
    sample = x[:64 * 1027]
    compressed = codec.encode(sample, 64, block_shift=4)
    buffers, arguments = _comp(gpu, compressed)
    seed = 0x5EED1234
    expected = sample
    reader = "comp"
    if rounds:
        reader = "comp_masked"
        arguments = [*arguments, seed, rounds]
        expected = ref.apply_mask(sample, seed, rounds)
    reference_y, reference_chains = ref.challenge(expected, 123, chains, 7, 64)
    output = cp.zeros(chains, cp.uint64)
    gpu.prepare()
    answer = gpu.challenge(reader, [*arguments, sample.size // 64], 123, chains, 7, 4, output.data.ptr)
    assert answer == reference_y
    assert np.array_equal(output.get(), reference_chains)


@pytest.mark.parametrize("rounds", [1, 16, 64])
def test_masked_gpu_bulk_repeated_answers(gpu, x, rounds):
    from neumann.methods import MaskRegenGPUBulk

    sample = x[:64 * 1027]
    compressed = codec.encode(sample, gpu.item_bytes, block_shift=4)
    seed = 0x5EED1234
    masked = ref.apply_mask(sample, seed, rounds)
    attack = MaskRegenGPUBulk(gpu, compressed, seed, rounds)
    try:
        for nonce in (7, 7, 99):
            expected, _ = ref.challenge(masked, nonce, 33, 17, gpu.item_bytes)
            attack.prepare()
            assert attack.answer(nonce, 33, 17) == expected
        assert np.array_equal(gpu.download(attack.d), masked)
        assert attack.resident == compressed.nbytes
        assert attack.challenge_extra == sample.nbytes
    finally:
        attack.close()
