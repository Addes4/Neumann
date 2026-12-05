import secrets

import numpy as np
import pytest

from neumann import methods, ref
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
