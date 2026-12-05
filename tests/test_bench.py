"""Timing policy checks that do not require model downloads or a GPU."""

from types import SimpleNamespace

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
