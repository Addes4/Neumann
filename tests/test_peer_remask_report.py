import json

from neumann import peer_remask_report


def _samples(gpu0, gpu1=None, honest=1.0, n=100):
    return [dict(response_ms=gpu0, peer_response_ms=gpu1, paired_honest_ms=honest,
                 paired_honest_peer_ms=None if gpu1 is None else honest) for _ in range(n)]


def _result(mode, gpu1_slow_from=None, quick=False):
    busy = mode == "busy"
    common = dict(state_kind="kv", case="different", mask_rounds=4, regime="bandwidth", chain_length=256,
                  peer_mode=mode)
    records = [dict(common, method="honest", peer_fraction=None, samples=_samples(1.0, 1.0 if busy else None))]
    for share, gpu0 in [(0.0, 1.0), (0.1, 1.02), (0.2, 1.04), (0.5, 1.2), (1.0, 2.0)]:
        gpu1 = None
        if busy:
            gpu1 = 1.3 if gpu1_slow_from is not None and share >= gpu1_slow_from else 1.0
        records.append(dict(common, method="peer_shared", peer_fraction=share, samples=_samples(gpu0, gpu1)))
    return dict(experiment="peer-remask", run_id="r", quick=quick, run_status="completed",
                env=dict(gpu="NVIDIA H100 80GB HBM3", peer=dict(gpu_uuids=["a", "b"])), records=records,
                mask_stream=[dict(mask_rounds=4, vs_theoretical_hbm=0.6)])


def test_busy_share_needs_both_gpus_and_loader_skips_quick(tmp_path):
    (tmp_path / "idle.json").write_text(json.dumps(_result("idle")))
    (tmp_path / "busy.json").write_text(json.dumps(_result("busy", gpu1_slow_from=0.2)))
    (tmp_path / "quick.json").write_text(json.dumps(_result("idle", quick=True)))
    rows, streams = peer_remask_report.load([tmp_path])
    by_mode = {row["mode"]: row for row in rows}
    assert len(rows) == 2 and set(by_mode) == {"idle", "busy"}
    idle = by_mode["idle"]["crossings"]["D+0.05"]
    assert idle["status"] == "finite" and abs(idle["share"] - (0.2 + 0.3 * (0.05 - 0.04) / (0.2 - 0.04))) < 1e-9
    busy = by_mode["busy"]["crossings"]["D+0.05"]
    assert busy["last_pass"] == 0.1  # GPU 1 misses its own deadline from 20%, although GPU 0 alone would pass
    assert by_mode["idle"]["crossings"]["D+0.5"]["share"] > 0.5
    assert streams[("H100", 4)] == [0.6, 0.6]
    text = peer_remask_report.render(rows, streams)
    assert "| H100 | different | 4 | busy | 1 |" in text and "60%" in text
