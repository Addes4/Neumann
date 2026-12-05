import numpy as np

from neumann import methods, peer_partial_report
from neumann.backend import CPUBackend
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
    samples = [dict(paired_honest_ms=2.0, paired_honest_peer_ms=None if peer_p95 is None else 2.0)] * 10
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
