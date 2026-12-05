import secrets

import numpy as np
import pytest

from neumann import codec, methods, ref
from neumann.backend import CPUBackend


@pytest.mark.parametrize("rounds", [0, 1, 4])
@pytest.mark.parametrize("fraction", [0.0, 0.5, 0.99])
def test_partial_compression_global_mask(rounds, fraction):
    backend = CPUBackend(64)
    random = np.random.default_rng(43)
    values = random.normal(size=32 * 513).astype(np.float32)
    raw = (values.view(np.uint32) >> 16).astype("<u2").view(np.uint8)
    masked = raw.copy()
    seed = 0x5EED1234
    if rounds:
        backend.mask_apply(masked.ctypes.data, masked.size // 4, seed, rounds)
    method = methods.RedteamPartialCompression(backend, raw, seed, rounds, fraction, stride=1)
    try:
        for chains, length in [(1, 0), (33, 1), (257, 17)]:
            nonce = secrets.randbits(64)
            expected, _ = ref.challenge(masked, nonce, chains, length, 64)
            assert method.answer(nonce, chains, length) == expected
        assert method.resident == max(method.extra["raw_prefix_bytes"], 16) + method.extra["compressed_suffix_bytes"]
    finally:
        method.close()


def test_cached_suffix_encoding():
    backend = CPUBackend(64)
    raw = np.zeros(64 * 33, dtype=np.uint8)
    compressed = codec.encode(raw[64 * 16:], 64)
    method = methods.RedteamPartialCompression(
        backend, raw, 159, 1, 16 / 33, stride=1, compressed=compressed
    )
    try:
        masked = ref.apply_mask(raw, 159, 1)
        expected, _ = ref.challenge(masked, 93, 33, 17, 64)
        assert method.answer(93, 33, 17) == expected
    finally:
        method.close()


def test_gpu_partial_compression_and_honest8():
    cupy = pytest.importorskip("cupy")
    try:
        available = cupy.cuda.runtime.getDeviceCount()
    except cupy.cuda.runtime.CUDARuntimeError:
        available = 0
    if not available:
        pytest.skip("no CUDA GPU")
    from neumann.backend import GPUBackend

    backend = GPUBackend(64)
    random = np.random.default_rng(73)
    values = random.normal(size=32 * 513).astype(np.float32)
    values[::97] = 0
    values[::113] = 1e25
    raw = (values.view(np.uint32) >> 16).astype("<u2").view(np.uint8)
    for rounds in [0, 1, 4]:
        masked = ref.apply_mask(raw, 159, rounds) if rounds else raw
        honest = methods.Honest(backend, raw, 159, rounds)
        try:
            for stride in [8, 16, 32]:
                alternative = methods.redteam_honest_lanes(honest, stride)
                for chains, length in [(1, 0), (33, 1), (257, 17)]:
                    expected, _ = ref.challenge(masked, 93, chains, length, 64)
                    alternative.prepare()
                    assert alternative.answer(93, chains, length) == expected
            for fraction in [0.0, 0.5, 0.99]:
                for stride, cold in [(1, False), (4, False), (8, False), (16, False), (32, False), (4, True)]:
                    method = methods.RedteamPartialCompression(
                        backend, raw, 159, rounds, fraction, stride, cold=cold
                    )
                    try:
                        for chains, length in [(1, 0), (33, 1), (257, 17)]:
                            expected, _ = ref.challenge(masked, 93, chains, length, 64)
                            method.prepare()
                            assert method.answer(93, chains, length) == expected
                    finally:
                        method.close()
        finally:
            honest.close()
