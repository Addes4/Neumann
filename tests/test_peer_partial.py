import copy
import hashlib
import json

import numpy as np
import pytest

from neumann import methods, peer_partial_report
from neumann.backend import CPUBackend
from neumann.bench import stats
from neumann.peer_partial import Peer, PeerChallenge, PeerPartialOffload, WithPeer, time_pair, validate


def test_peer_offload_matches_honest_in_both_modes_on_cpu():
    backend = CPUBackend(64)
    state = np.random.default_rng(0).integers(0, 256, 64 * 4096, dtype=np.uint8)
    honest = methods.Honest(backend, state)
    peer = Peer(backend)
    challenge = PeerChallenge(peer, state)
    profile = dict(warmup=1)
    for share in (0.0, 0.3, 1.0):
        attack = PeerPartialOffload(backend, peer, state, share, 0)
        for busy in (False, True):
            cheat = WithPeer(attack, challenge, busy)
            baseline = WithPeer(honest, challenge, busy)
            checks = validate(cheat, honest, state, 64, 16)
            assert all(check["ok"] for check in checks)
            assert all(check.get("peer_ok", True) for check in checks)
            samples = time_pair(cheat, baseline, baseline, 64, 16, 4, 10.0, profile, backend)
            assert len(samples) == 4
            assert all(sample["paired_answer_matches"] for sample in samples)
            assert all((sample["peer_ms"] is not None) == busy for sample in samples)
        attack.close()
    challenge.close()
    honest.close()


def _record(mode, share, p95, peer_p95=None, p99=None):
    timing = dict(median=p95 - 0.01, p95=p95, p99=p99 if p99 is not None else p95 + 0.01)
    peer = None if peer_p95 is None else dict(median=peer_p95 - 0.01, p95=peer_p95, p99=peer_p95 + 0.01)
    samples = [dict(response_ms=p95, peer_ms=peer_p95, paired_honest_ms=2.0,
                    paired_honest_peer_ms=None if peer_p95 is None else 2.0) for _ in range(10)]
    return dict(state_kind="kv", regime="bandwidth", mask_rounds=1, chains=1000, chain_length=256,
                method="honest" if share is None else "peer_offload", peer_mode=mode, peer_fraction=share,
                timing_ms=timing, peer_ms=peer, samples=samples)


def test_report_busy_share_is_limited_by_the_slower_gpu():
    # GPU 0 alone would pass up to 20%; GPU 1 is slowed past its deadline from 10%, so busy stops near 5%.
    records = [_record("idle", None, 2.0, p99=2.0), _record("busy", None, 2.0, 2.0, p99=2.0)]
    for share, idle, gpu0, gpu1 in [(0.0, 1.9, 1.9, 1.9), (0.05, 1.95, 1.95, 2.0), (0.1, 2.0, 2.0, 2.2),
                                    (0.2, 2.04, 2.04, 2.4), (0.3, 2.5, 2.5, 2.6)]:
        records += [_record("idle", share, idle), _record("busy", share, gpu0, gpu1)]
    result = dict(run_id="r", env=dict(gpu="NVIDIA H100 80GB HBM3", peer=dict(gpu_uuids=["GPU-a", "GPU-b"])),
                  records=records, peer_probes=[dict(peer_copy_GBps=400.0)], host_probes=[dict(h2d_GBps=55.0)])
    (row,) = peer_partial_report.container_rows(result, "x.json")
    idle = row["modes"]["idle"]["crossings"]["0.05"]["share"]
    busy = row["modes"]["busy"]["crossings"]["0.05"]
    assert idle["status"] == "finite" and np.isclose(idle["share"], 0.2 + 0.1 * (2.05 - 2.04) / (2.5 - 2.04))
    assert busy["gpu0"]["share"] > busy["share"]["share"]
    assert busy["gpu1"]["last_pass"] == 0.05 and busy["share"]["last_pass"] == 0.05
    assert np.isclose(row["modes"]["busy"]["interleaved_honest_p99_ms"], 2.0)
    assert "H100" in peer_partial_report.render([row])


def test_joint_p95_preserves_disjoint_gpu_tail_failures():
    # Each GPU misses on only four samples; together they miss on eight different challenges.
    baseline = _record("busy", None, 1.0, 1.0, p99=1.0)
    baseline["peer_ms"]["p99"] = 1.0
    control = _record("busy", 0.0, 0.9, 0.9)
    attack = _record("busy", 0.1, 1.0, 1.0)
    attack["samples"] = [dict(response_ms=1.2 if index < 4 else 1.0,
                               peer_ms=1.2 if 4 <= index < 8 else 1.0,
                               paired_honest_ms=1.0, paired_honest_peer_ms=1.0) for index in range(100)]
    attack["timing_ms"] = stats([sample["response_ms"] for sample in attack["samples"]])
    attack["peer_ms"] = stats([sample["peer_ms"] for sample in attack["samples"]])
    result = dict(run_id="joint-tail", env=dict(gpu="H100"), records=[baseline, control, attack])
    (row,) = peer_partial_report.container_rows(result, "not-a-real-file.json")
    busy = row["modes"]["busy"]
    found = busy["crossings"]["0.05"]
    assert found["gpu0"]["last_pass"] == found["gpu1"]["last_pass"] == 0.1
    assert found["marginal_share"]["status"] == "above_grid"
    assert found["share"]["last_pass"] == 0.0
    measured = busy["joint"]["standalone"][1]
    assert np.isclose(measured["p95_excess_ms"], 0.2)
    accepted = measured["acceptance"]["0.05"]
    assert accepted["passed"] == 92 and accepted["n"] == 100
    assert accepted["gpu0_passed"] == accepted["gpu1_passed"] == 96
    assert accepted["wilson95"][0] < accepted["fraction"] < accepted["wilson95"][1]


def _saved_result():
    records = []
    for mode in ("idle", "busy"):
        for share in (None, 0.0, 0.1):
            record = _record(mode, share, 1.0, 1.0 if mode == "busy" else None)
            record["y_matches_honest"] = True
            samples = [dict(nonce=f"{index:016x}", answer="0000000000000001", response_ms=1.0,
                            peer_ms=1.0 if mode == "busy" else None) for index in range(100)]
            if share is not None:
                for sample in samples:
                    sample.update(paired_honest_ms=1.0, paired_honest_peer_ms=1.0 if mode == "busy" else None,
                                  paired_honest_answer="0000000000000001", paired_answer_matches=True)
            record["samples"] = samples
            record["timing_ms"] = stats([sample["response_ms"] for sample in samples])
            record["peer_ms"] = stats([sample["peer_ms"] for sample in samples]) if mode == "busy" else None
            records.append(record)
    return dict(experiment="peer-partial", run_id="saved-peer", run_status="completed", quick=False,
                env=dict(gpu="H100"), config=dict(peer_shares=[0.0, 0.1]), records=records,
                correctness=[dict(checks=[dict(ok=True, peer_ok=True)])], errors=[])


def test_loaded_peer_report_validates_saved_samples_and_retains_source_hash(tmp_path):
    path = tmp_path / "saved.json"
    path.write_text(json.dumps(_saved_result()))
    (row,) = peer_partial_report.load([path])
    assert row["source_sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    assert row["modes"]["busy"]["joint"]["standalone"][0]["acceptance"]["0.05"]["passed"] == 100
    text = peer_partial_report.render([row])
    assert "extra tail" in text and "different physical GPU pairs" in text
    assert "Wilson 95%" in text and "100/100" in text


@pytest.mark.parametrize("error", ["recorded_error", "correctness", "answer", "quantile", "coverage", "peer_timing", "nonce"])
def test_completed_peer_result_cannot_hide_corrupt_evidence(error):
    result = copy.deepcopy(_saved_result())
    record = result["records"][-1]
    if error == "recorded_error":
        result["errors"].append(dict(error="failed"))
    elif error == "correctness":
        result["correctness"][0]["checks"][0]["peer_ok"] = False
    elif error == "answer":
        record["samples"][0]["answer"] = "0000000000000002"
    elif error == "quantile":
        record["timing_ms"]["p95"] += 0.1
    elif error == "coverage":
        result["records"].pop()
    elif error == "peer_timing":
        record["samples"][0]["peer_ms"] = None
    else:
        record["samples"][1]["nonce"] = record["samples"][0]["nonce"]
    with pytest.raises(ValueError):
        peer_partial_report.validate_result(result)
