import numpy as np
import pytest

from neumann import ref
from neumann.backend import CPUBackend
from neumann.masked_partial import save_result, validate_method
from neumann.methods import Honest, MaskedPartialOffload


@pytest.mark.parametrize("rounds", [0, 1, 4])
@pytest.mark.parametrize("share", [0.0, 0.001, 0.0025, 0.01, 1.0])
def test_masked_partial_exact_answers(rounds, share):
    backend = CPUBackend(64)
    state = np.random.default_rng(42).integers(0, 256, 64 * 10001, dtype=np.uint8)
    masked = state.copy()
    if rounds:
        backend.mask_apply(masked.ctypes.data, masked.size // 4, 1234, rounds)
        assert np.array_equal(masked, ref.apply_mask(state, 1234, rounds))
    honest = Honest(backend, state, 1234, rounds)
    attack = MaskedPartialOffload(backend, masked, share, rounds)
    try:
        checks = validate_method(attack, honest, masked, 257, 32)
        assert all(check["ok"] for check in checks)
        assert attack.mask_rounds == rounds
        assert attack.resident == round((state.size // 64) * (1 - share)) * 64
        assert attack.name == "partial_offload"
    finally:
        attack.close()
        honest.close()


def test_save_does_not_publish_latest(tmp_path):
    path = tmp_path / "target.json"
    save_result({"records": []}, path)
    assert path.exists()
    assert not (tmp_path / "latest.json").exists()
