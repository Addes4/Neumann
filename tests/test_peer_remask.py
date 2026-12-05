"""Known-key peer transcoding must reproduce the target GPU's exact state bytes.

These are synthetic correctness checks only. GPU tests use one device's allocations to exercise both CUDA
reader paths; actual peer access and deadline behavior require the separate two-GPU experiment.
"""

import os

import numpy as np
import pytest

from neumann import ref
from neumann.backend import CPUBackend, GPUBackend


MASKS = [
    (0x12345678, 1, 0x87654321, 1),
    (0, 4, 0xFFFFFFFF, 7),
    (0x12345678, 0, 0x87654321, 4),
    (0x12345678, 4, 0x87654321, 0),
    (0x12345678, 0, 0x87654321, 0),
    (0x12345678, 4, 0x12345678, 4),
    (0x12345678, 1, 0x12345678, 4),
    (0xFFFFFFFF, 64, 0, 16),
]


@pytest.fixture(scope="module", params=[16, 64])
def cpu(request):
    return CPUBackend(request.param)


@pytest.fixture(scope="module", params=[16, 64])
def gpu(request):
    required = os.environ.get("NEUMANN_REQUIRE_GPU") == "1"
    if required:
        import cupy as cp
    else:
        cp = pytest.importorskip("cupy")
    try:
        count = cp.cuda.runtime.getDeviceCount()
    except cp.cuda.runtime.CUDARuntimeError as error:
        if required or error.status not in (35, 100):
            raise
        pytest.skip(f"no GPU/driver: {error}")
    if count == 0:
        if required:
            raise RuntimeError("GPU smoke requires a CUDA device")
        pytest.skip("no GPU")
    return GPUBackend(request.param)


def _masked(raw, seed, rounds):
    return ref.apply_mask(raw, seed, rounds) if rounds else raw.copy()


def _check_reader(backend, nd, masks):
    ib, n, chains, length = backend.item_bytes, 31, 37, 19
    source_seed, source_rounds, target_seed, target_rounds = masks
    raw = np.random.default_rng(42).integers(0, 256, ib * n, dtype=np.uint8)
    source = _masked(raw, source_seed, source_rounds)
    target = _masked(raw, target_seed, target_rounds)
    # Keep one full peer state, and pass an interior pointer to its tail: no second peer-tail allocation.
    peer = backend.device(source.nbytes)
    local = backend.device(max(nd * ib, 16))
    backend.upload(peer, source)
    backend.upload(local, target[:nd * ib])
    args = [local.addr, peer.addr + nd * ib, nd, n, *masks]
    try:
        for nonce in (0, 0xFFFFFFFFFFFFFFFF):
            expected, expected_chains = ref.challenge(target, nonce, chains, length, ib)
            strides = (1, 32, 4) if backend.kind == "gpu" and ib == 64 else (1, 32)
            for stride in strides:
                if backend.kind == "gpu":
                    output = backend.cp.zeros(chains, backend.cp.uint64)
                    out_address = output.data.ptr
                else:
                    output = np.zeros(chains, np.uint64)
                    out_address = output.ctypes.data
                backend.prepare()
                actual = backend.challenge("split_remask", args, nonce, chains, length, stride, out_address)
                assert actual == expected
                per_chain = output.get() if backend.kind == "gpu" else output
                assert np.array_equal(per_chain, expected_chains)
        # Conversion happens in registers and must leave the neighbour's own representation intact.
        assert np.array_equal(backend.download(peer), source)
        assert np.array_equal(backend.download(local)[:nd * ib], target[:nd * ib])
    finally:
        local.close()
        peer.close()


@pytest.mark.parametrize("nd", [0, 1, 7, 30, 31])
@pytest.mark.parametrize("masks", MASKS)
def test_cpu_split_remask_exact_and_nonmutating(cpu, nd, masks):
    _check_reader(cpu, nd, masks)


@pytest.mark.parametrize("nd", [0, 1, 7, 30, 31])
@pytest.mark.parametrize("masks", MASKS)
def test_gpu_split_remask_exact_and_nonmutating(gpu, nd, masks):
    _check_reader(gpu, nd, masks)
