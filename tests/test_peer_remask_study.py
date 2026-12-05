import contextlib
import os
from types import SimpleNamespace

import numpy as np
import pytest

from neumann import methods, ref
from neumann.backend import CPUBackend, GPUBackend
from neumann.peer_partial import Peer
from neumann.peer_remask import PairTimer, RawLender, SharedBorrower, record, sample_pairs, validate_pair


def test_shared_lender_reuses_storage_and_both_answers_match_different_masks():
    backend = CPUBackend(64)
    peer = Peer(backend)
    timer = PairTimer(backend, peer)
    raw = np.random.default_rng(9).integers(0, 256, 64 * 1024, dtype=np.uint8)
    masked_a, masked_b = ref.apply_mask(raw, 7, 4), ref.apply_mask(raw, 19, 4)
    honest_a, honest_b = methods.Honest(backend, raw, 7, 4), methods.Honest(backend, raw, 19, 4)
    try:
        for case in ("different", "raw"):
            lender = RawLender(backend, raw, 19, 4) if case == "raw" else honest_b
            donor = lender.x
            before = backend.download(donor).copy()
            try:
                for share in (0, 0.3, 1):
                    borrower = SharedBorrower(backend, masked_a, donor, share, 19, 0 if case == "raw" else 4,
                                              7, 4, case)
                    try:
                        assert len(borrower.bufs) == 1  # only the local prefix is owned
                        assert borrower.logical_peer_bytes == raw.nbytes
                        assert validate_pair(timer, (borrower, lender), (masked_a, masked_b))["ok"]
                        pair, honest = (borrower, lender), (honest_a, honest_b)
                        samples = sample_pairs(timer, pair, honest, honest, 17, 7, 2, 0, True)
                        assert all(sample["paired_answer_matches"] for sample in samples)
                        assert samples[0]["nonces"][0] != samples[0]["nonces"][1]
                        r = record(samples, "peer_shared", "kv", {"bytes": raw.nbytes, "sha256": "test"},
                                   case, 4, 17, "latency", 7, "busy", "self", borrower.actual_share)
                        assert r["extra_peer_tail_bytes"] == 0
                        assert r["gpu0_logical_state_bytes"] + r["gpu1_logical_state_bytes"] == (
                            2 * raw.nbytes - r["logical_state_bytes_saved"])
                    finally:
                        borrower.close()
                    np.testing.assert_array_equal(backend.download(donor), before)
            finally:
                if lender is not honest_b:
                    lender.close()
    finally:
        honest_a.close()
        honest_b.close()


def test_gpu_pair_timer_async_readback_on_one_device():
    # This verifies readback/event correctness, not peer speed or concurrent multi-GPU scheduling.
    if os.environ.get("NEUMANN_REQUIRE_GPU") == "1":
        import cupy as cp
    else:
        cp = pytest.importorskip("cupy")
    if cp.cuda.runtime.getDeviceCount() < 1:
        pytest.skip("no GPU")
    backend, lender_backend = GPUBackend(64), GPUBackend(64)
    peer = SimpleNamespace(be=lender_backend, ctx=contextlib.nullcontext)
    timer = PairTimer(backend, peer)
    raw = np.random.default_rng(42).integers(0, 256, 64 * 1024, dtype=np.uint8)
    target, source = ref.apply_mask(raw, 7, 4), ref.apply_mask(raw, 19, 4)
    honest0, honest1 = methods.Honest(backend, raw, 7, 4), methods.Honest(lender_backend, raw, 19, 4)
    lender = RawLender(lender_backend, raw, 19, 4)
    borrower = SharedBorrower(backend, target, lender.x, 0.3, 19, 0, 7, 4, "raw")
    try:
        assert validate_pair(timer, (borrower, lender), (target, source))["ok"]
        honest, attack = (honest0, honest1), (borrower, lender)
        samples = sample_pairs(timer, attack, honest, honest, 37, 19, 4, 0, True)
        assert all(sample["paired_answer_matches"] for sample in samples)
        assert all(sample["response_ms"] > 0 and sample["peer_response_ms"] > 0 for sample in samples)
        assert {sample["first_device"] for sample in samples} == {0, 1}
    finally:
        borrower.close()
        lender.close()
        honest0.close()
        honest1.close()
