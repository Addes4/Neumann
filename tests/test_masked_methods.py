import numpy as np
import pytest

from neumann import codec, methods, ref
from neumann.backend import CPUBackend
from tests.test_core import bf16_bytes


@pytest.mark.parametrize("item_bytes", [16, 64])
@pytest.mark.parametrize("rounds", [1, 4, 16, 64])
def test_masked_cpu_and_gpu_bulk_algorithm(item_bytes, rounds):
    backend = CPUBackend(item_bytes)
    source = bf16_bytes(32 * 1031)
    seed = 0x5EED1234
    masked = ref.apply_mask(source, seed, rounds)
    compressed = codec.encode(source, item_bytes, block_shift=4)
    attacks = [
        methods.MaskedCPUCompute(backend, masked, rounds),
        methods.MaskedZeroCopy(backend, masked, rounds),
        methods.MaskRegenGPUBulk(backend, compressed, seed, rounds),
    ]
    try:
        for attack in attacks:
            assert attack.mask_rounds == rounds
            for nonce in (0, 123, 123, 0xFFFFFFFFFFFFFFFF):
                expected, _ = ref.challenge(masked, nonce, 33, 17, item_bytes)
                attack.prepare()
                assert attack.answer(nonce, 33, 17) == expected
            if isinstance(attack, methods.MaskRegenGPUBulk):
                assert np.array_equal(attack.d.view, masked)
                assert attack.challenge_extra == source.nbytes
    finally:
        for attack in attacks:
            attack.close()


@pytest.mark.parametrize("item_bytes", [16, 64])
def test_zero_prefix_compressed_wrapper(item_bytes):
    backend = CPUBackend(item_bytes)
    source = bf16_bytes(32 * 1031)
    compressed = codec.encode(source, item_bytes, block_shift=4)
    attack = methods.CompSplitReader(backend, compressed)
    try:
        assert attack.resident == compressed.nbytes
        for nonce in (0, 123, 0xFFFFFFFFFFFFFFFF):
            expected, _ = ref.challenge(source, nonce, 33, 17, item_bytes)
            attack.prepare()
            assert attack.answer(nonce, 33, 17) == expected
    finally:
        attack.close()
