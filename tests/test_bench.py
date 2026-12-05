"""Timing policy checks that do not require model downloads or a GPU."""

from types import SimpleNamespace

import numpy as np

from neumann import bench


class FakeMethod:
    parts = None

    def __init__(self, name):
        self.name = name
        self.be = SimpleNamespace(kind="cpu")
        self.calls = 0

    def prepare(self):
        pass

    def answer(self, nonce, chains, length):
        self.calls += 1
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
