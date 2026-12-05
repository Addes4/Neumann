"""Timing policy checks that do not require model downloads or a GPU."""

import json
from types import SimpleNamespace

import numpy as np
import pytest

from neumann import bench


class FakeMethod:
    parts = None

    def __init__(self, name):
        self.name = name
        self.be = SimpleNamespace(kind="cpu")
        self.calls = 0
        self.nonces = []

    def prepare(self):
        pass

    def answer(self, nonce, chains, length):
        self.calls += 1
        self.nonces.append(nonce)
        return nonce


def test_alternative_honest_layout_is_not_paired():
    baseline = FakeMethod("honest")
    alternative = FakeMethod("honest")
    profile = {"warmup": 0, "warmup_s": 0}
    timing, paired, difference, matches, checked = bench.time_method(
        alternative, baseline, 1, 1, profile, 200, 10
    )
    assert timing["n"] == 200
    assert alternative.calls == 200
    assert baseline.calls == 0
    assert paired is None
    assert difference is None
    assert matches
    assert checked == 0
    assert len(alternative.last_samples) == timing["n"]
    for sample, nonce in zip(alternative.last_samples, alternative.nonces):
        assert sample == {
            "nonce": f"{nonce:016x}",
            "answer": f"{nonce:016x}",
            "response_ms": sample["response_ms"],
            "paired_honest_answer": None,
            "paired_honest_ms": None,
            "paired_difference_ms": None,
        }
    assert bench.stats([sample["response_ms"] for sample in alternative.last_samples]) == timing


def test_cheater_keeps_paired_correctness_checks():
    baseline = FakeMethod("honest")
    cheater = FakeMethod("compress_perread")
    profile = {"warmup": 0, "warmup_s": 0}
    timing, paired, difference, matches, checked = bench.time_method(
        cheater, baseline, 1, 1, profile, 7, 10
    )
    assert timing["n"] == paired["n"] == difference["n"] == 7
    assert cheater.calls == baseline.calls == checked == 7
    assert matches
    assert len(cheater.last_samples) == timing["n"]
    assert cheater.nonces == baseline.nonces
    for sample, nonce in zip(cheater.last_samples, cheater.nonces):
        assert sample["nonce"] == sample["answer"] == sample["paired_honest_answer"] == f"{nonce:016x}"
        assert sample["paired_answer_matches"] is True
        assert sample["paired_difference_ms"] == sample["response_ms"] - sample["paired_honest_ms"]
    assert bench.stats([sample["response_ms"] for sample in cheater.last_samples]) == timing
    assert bench.stats([sample["paired_honest_ms"] for sample in cheater.last_samples]) == paired
    assert bench.stats([sample["paired_difference_ms"] for sample in cheater.last_samples]) == difference
    json.dumps(cheater.last_samples)


def test_timed_samples_exclude_warmup_and_rewarm_and_keep_fresh_nonces(monkeypatch):
    baseline = FakeMethod("honest")
    baseline.be.kind = "gpu"
    cheater = FakeMethod("compress_perread")
    generated = []
    order = []
    clock = iter(range(1000))

    def nonce(bits):
        assert bits == 64
        generated.append(len(generated) + 1)
        return generated[-1]

    def answer(method, value, chains, length):
        order.append((method.name, value))
        return FakeMethod.answer(method, value, chains, length)

    monkeypatch.setattr(bench.secrets, "randbits", nonce)
    monkeypatch.setattr(bench.time, "perf_counter", lambda: next(clock))
    monkeypatch.setattr(cheater, "answer", lambda *args: answer(cheater, *args))
    monkeypatch.setattr(baseline, "answer", lambda *args: answer(baseline, *args))
    result = bench.time_method(
        cheater, baseline, 1, 1, {"warmup": 2, "warmup_s": 0, "rewarm_ms": 1}, 7, 10
    )
    assert len(result) == 5
    assert len(generated) == 2 + 7 + 2 * 7
    assert cheater.calls == 2 + 7
    assert baseline.calls == 3 * 7
    timed_nonces = [int(sample["nonce"], 16) for sample in cheater.last_samples]
    assert timed_nonces == generated[2::3]
    assert len(set(timed_nonces)) == result[0]["n"] == 7
    for index, value in enumerate(timed_nonces):
        timed_order = [name for name, called_nonce in order if called_nonce == value]
        if index % 2 == 0:
            assert timed_order == ["compress_perread", "honest"]
        else:
            assert timed_order == ["honest", "compress_perread"]


def test_sample_collection_is_outside_measured_interval(monkeypatch):
    measuring = False

    class CheckedInteger(int):
        def __format__(self, spec):
            assert not measuring
            return super().__format__(spec)

    class CheckedMethod(FakeMethod):
        def prepare(self):
            assert not measuring

        def answer(self, nonce, chains, length):
            assert measuring
            assert self.last_samples == []
            return CheckedInteger(nonce)

    def clock():
        nonlocal measuring
        measuring = not measuring
        if measuring:
            return 0
        return 1_000_000

    def nonce(bits):
        assert not measuring
        return CheckedInteger(42)

    monkeypatch.setattr(bench.time, "perf_counter_ns", clock)
    monkeypatch.setattr(bench.secrets, "randbits", nonce)
    method = CheckedMethod("honest")
    result = bench.time_method(method, method, 1, 1, {"warmup": 0, "warmup_s": 0}, 1, 10)
    assert not measuring
    assert result[0]["median"] == method.last_samples[0]["response_ms"] == 1


def test_mismatched_paired_answer_is_retained(monkeypatch):
    baseline = FakeMethod("honest")
    cheater = FakeMethod("compress_perread")
    monkeypatch.setattr(cheater, "answer", lambda nonce, chains, length: nonce ^ 1)
    result = bench.time_method(cheater, baseline, 1, 1, {"warmup": 0, "warmup_s": 0}, 3, 10)
    assert result[3:] == (False, 3)
    for sample in cheater.last_samples:
        assert int(sample["answer"], 16) == int(sample["paired_honest_answer"], 16) ^ 1
        assert sample["paired_answer_matches"] is False


def test_sample_count_matches_early_stop_and_samples_are_replaced(monkeypatch):
    ticks = iter(range(0, 100_000_000_000, 1_000_000_000))
    monkeypatch.setattr(bench.time, "perf_counter_ns", lambda: next(ticks))
    method = FakeMethod("honest")
    profile = {"warmup": 0, "warmup_s": 0}
    first = bench.time_method(method, method, 1, 1, profile, 20, 0)
    first_samples = method.last_samples
    first_snapshot = json.dumps(first_samples)
    second = bench.time_method(method, method, 1, 2, profile, 2, 10)
    assert len(first) == len(second) == 5
    assert first[0]["n"] == len(first_samples) == 5
    assert second[0]["n"] == len(method.last_samples) == 2
    assert first_samples is not method.last_samples
    assert json.dumps(first_samples) == first_snapshot


def test_run_point_snapshots_samples_across_successive_points(monkeypatch):
    state = np.zeros(64, np.uint8)
    backend = SimpleNamespace(kind="cpu", last_block=1)
    backend.device = lambda size: SimpleNamespace(addr=0, close=lambda: None)
    backend.upload = lambda *args: None
    backend.challenge = lambda reader, args, nonce, chains, length: nonce
    method = FakeMethod("honest")
    method.family = "honest"
    method.variant = "fake"
    method.stride = 1
    method.honest_fraction = 1
    method.mask_rounds = 0
    method.resident = 64
    method.challenge_extra = 0
    method.notes = ""
    method.extra = {}
    method.close = lambda: None
    monkeypatch.setattr(bench, "build_state", lambda *args, **kwargs: (state, {"model": "fake"}, None, None))
    monkeypatch.setattr(bench.codec, "encode", lambda *args: SimpleNamespace(nbytes=64, n_exc=0))
    monkeypatch.setattr(bench.codec, "report", lambda *args: [])
    monkeypatch.setattr(bench.M, "Honest", lambda *args: method)
    monkeypatch.setattr(bench.ref, "challenge", lambda state, nonce, *args: (nonce, None))
    monkeypatch.setattr(bench, "decode_check", lambda *args: True)
    profile = dict(bench.PROFILES["cpu"], chains=[1], lengths=[1, 2], honest_runs=2, warmup=0, warmup_s=0)
    results = {"states": [], "compression": [], "correctness": [], "records": [], "skipped": []}

    def guarded(description, function, base=None):
        function()

    bench.run_state(
        "kv", profile, backend, backend, {"gpu": "none"}, results, ["honest"],
        SimpleNamespace(phase_set={"sweep"}), guarded
    )
    first, second = results["records"]
    assert first["chain_length"] == 1
    assert second["chain_length"] == 2
    assert first["samples"] is not second["samples"]
    assert first["samples"] is not method.last_samples
    assert second["samples"] is not method.last_samples
    assert second["samples"][0] is not method.last_samples[0]
    assert len(first["samples"]) == first["timing_ms"]["n"] == 2
    assert len(second["samples"]) == second["timing_ms"]["n"] == 2
    snapshot = json.dumps(results["records"])
    method.last_samples[0]["answer"] = "changed"
    method.last_samples.clear()
    assert json.dumps(results["records"]) == snapshot


def test_state_cache_tracks_microbatch_layout_and_validates_metadata(tmp_path, monkeypatch):
    monkeypatch.setenv("NEUMANN_STATE_CACHE", str(tmp_path))
    monkeypatch.setenv("NEUMANN_STATE_CACHE_WRITE", "1")
    builds = []

    def build(kind, profile, backend):
        builds.append(profile["micro_batch"])
        return np.zeros(64, np.uint8), {"model": profile["model"]}, None, None

    monkeypatch.setattr(bench, "_build_state", build)
    profile = dict(bench.PROFILES["cpu"])
    first = bench.build_state("kv", profile, None)
    second = bench.build_state("kv", profile, None)
    assert first[1]["state_cache"] == "miss"
    assert second[1]["state_cache"] == "hit"
    different = dict(profile, micro_batch=profile["micro_batch"] + 1)
    assert bench._state_cache_path("kv", profile) != bench._state_cache_path("kv", different)
    third = bench.build_state("kv", different, None)
    assert third[1]["state_cache"] == "miss"
    assert len(builds) == 2


def test_cli_accepts_zero_mask_seed(tmp_path, monkeypatch):
    captured = {}

    def run_state(kind, profile, *arguments):
        captured["mask_seed"] = profile["mask_seed"]

    monkeypatch.setattr(bench, "run_state", run_state)
    monkeypatch.setattr(bench, "collect_env", lambda *arguments: {"gpu": "CPU", "backend": "cpu"})
    bench.main(["--profile", "cpu", "--states", "weights", "--phases", "mask",
                "--mask-seed", "0", "--out", str(tmp_path)])
    assert captured["mask_seed"] == 0


@pytest.mark.parametrize("flags", [
    ["--quick"], ["--states", "kv"], ["--phases", "sweep"], ["--methods", "honest"],
    ["--shard", "kv-honest"], ["--runs", "1"], ["--no-latest"],
])
def test_targeted_cli_preserves_existing_headline(tmp_path, monkeypatch, flags):
    from neumann import audit, backend, report

    headline = tmp_path / "latest.json"
    headline.write_text("existing complete headline")
    fake_backend = SimpleNamespace(kind="cpu")  # no CUDA allocation or model loading in this policy check
    monkeypatch.setattr(backend, "CPUBackend", lambda *args: fake_backend)
    monkeypatch.setattr(backend, "GPUBackend", lambda *args: fake_backend)
    monkeypatch.setattr(bench, "collect_env", lambda *args: dict(gpu="Test GPU", backend="gpu"))
    monkeypatch.setattr(bench, "run_state", lambda *args: None)
    monkeypatch.setattr(report, "plots", lambda *args: [])
    # Even an otherwise passing coverage audit cannot make a targeted invocation publish.
    monkeypatch.setattr(audit, "audit", lambda *args: {"ok": True})
    bench.main(["--profile", "t4", "--out", str(tmp_path), *flags])
    assert headline.read_text() == "existing complete headline"
    saved = [path for path in tmp_path.glob("*.json") if path != headline]
    assert len(saved) == 1
    assert json.loads(saved[0].read_text())["run_status"] == "completed"


@pytest.mark.parametrize("audit_ok", [False, True])
def test_full_cli_publishes_only_after_completion_and_passing_audit(tmp_path, monkeypatch, audit_ok):
    from neumann import audit, backend, report

    headline = tmp_path / "latest.json"
    headline.write_text("existing complete headline")
    fake_backend = SimpleNamespace(kind="cpu")
    monkeypatch.setattr(backend, "CPUBackend", lambda *args: fake_backend)
    monkeypatch.setattr(backend, "GPUBackend", lambda *args: fake_backend)
    monkeypatch.setattr(bench, "collect_env", lambda *args: dict(gpu="Test GPU", backend="gpu"))
    monkeypatch.setattr(report, "plots", lambda *args: [])
    statuses = []

    def run_state(*args):
        assert headline.read_text() == "existing complete headline"

    def checked_audit(result):
        statuses.append(result["run_status"])
        return {"ok": audit_ok}

    monkeypatch.setattr(bench, "run_state", run_state)
    monkeypatch.setattr(audit, "audit", checked_audit)
    bench.main(["--profile", "t4", "--out", str(tmp_path)])
    assert statuses == ["completed"]
    if audit_ok:
        assert json.loads(headline.read_text())["run_status"] == "completed"
    else:
        assert headline.read_text() == "existing complete headline"
