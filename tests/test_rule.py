import json
import math
from pathlib import Path

import pytest

from neumann import game, rule

ROOT = Path(__file__).resolve().parents[1]


def test_hideable_interpolates_from_honest_and_fits_measured_points():
    curve = [(0.01, 1.0), (0.05, 4.0)]
    assert rule.hideable(curve, 0.0) == (0.0, 0.0)
    assert rule.hideable(curve, 0.5) == (0.0, pytest.approx(0.005))
    assert rule.hideable(curve, 1.0) == (0.01, 0.01)
    assert rule.hideable(curve, 2.5) == (0.01, pytest.approx(0.03))
    assert rule.hideable(curve, 10.0) == (0.05, 0.05)


def test_hideable_never_rewards_a_larger_share():
    # a noisy curve that dips: the larger share cannot be cheaper than a smaller one
    fit, interp = rule.hideable([(0.01, 2.0), (0.05, 1.0)], 1.5)
    assert fit == 0.0 and interp == pytest.approx(0.0075)


def test_spec_bound_is_bytes_over_bandwidth():
    # 1 ms at 64 GB/s moves 64 MB; C*L*item = 6.4 GB -> 1%
    assert rule.spec_bound(1.0, 64.0, 100_000, 1_000, 64) == pytest.approx(0.01)
    assert rule.spec_bound(1e9, 64.0, 1, 1, 64) == 1.0


def test_spot_check_catches_more_when_more_is_hidden():
    assert rule.guessed_share(0.01, 0.01, 256) == 0.0
    small = rule.spot_check(0.011, 0.01, 256, 1, 1440)
    big = rule.spot_check(0.02, 0.01, 256, 1, 1440)
    assert 0 < small["catch_per_challenge"] < big["catch_per_challenge"] <= 1
    assert big["expected_hours_to_catch"] < small["expected_hours_to_catch"]
    assert rule.spot_check(0.02, 0.01, 256, 4, 1440)["catch_per_challenge"] > big["catch_per_challenge"]


def test_leak_and_opening_cost():
    lk = rule.leak(state_bytes=2 ** 30, length=256, item_bytes=64, k=1, per_day=1440)
    assert lk["share_opened_per_day"] == pytest.approx(1440 * 256 * 64 / 2 ** 30)
    assert lk["days_to_reveal_half"] == pytest.approx(math.log(2) / lk["share_opened_per_day"])
    c = rule.opening_cost(2 ** 30, 256, 64, 1, 1440)
    assert c["merkle_depth"] == 24 and c["bytes_per_opening"] == 256 * 64 + 256 * 24 * 32


def test_accusation_threshold_meets_the_false_accusation_target():
    n, q, alpha = 1440, 0.01, 1e-7
    m = rule.accusation_threshold(n, q, alpha)
    assert rule.binom_sf(m, n, q) <= alpha < rule.binom_sf(m - 1, n, q)
    assert m > n * q
    assert rule.accusation_threshold(n, q, 1e-3) < m


@pytest.fixture(scope="module")
def real():
    files = [ROOT / "results/20261205T022901106322Z_Tesla-T4_t4_sharded14.json", ROOT / "results/20261205T022817369070Z_H100-80GB-HBM3_h100_sharded14.json"]
    if not all(f.exists() for f in files):
        pytest.skip("results files missing")
    results = [json.loads(f.read_text()) for f in files]
    runs = [game.analyse(r) for r in results]
    return rule.build(results, runs, game.ASSUMPTIONS)


def test_real_rule_is_tagged_and_consistent(real):
    tags = set(real["tags"].split(" | "))

    def walk(v):
        if isinstance(v, dict):
            if "tag" in v and "value" in v:
                assert v["tag"] in tags, v
            for x in v.values():
                walk(x)
        elif isinstance(v, list):
            for x in v:
                walk(x)
    walk(real)
    for p in real["points"]:
        locs = list(p["by_location"].values())
        shares = [v["hideable_share"]["value"] for v in locs]
        assert shares == sorted(shares), "more jitter never hides less"
        if p["mask_rounds"] and p["masked_offload"] != "measured":
            assert locs[0]["hideable_share_measured"]["tag"] == "estimated"
    h100 = [p for p in real["points"] if "H100" in p["gpu"]]
    assert h100 and not any(p["fragile"] for p in h100)
    # H100: measured offload never beats a perfect PCIe link
    assert not any(v["exceeds_spec_bound"]["value"] for p in h100 for v in p["by_location"].values())


def test_real_summary_and_operator_cost(real):
    lines = rule.summary(real, game.ASSUMPTIONS)
    assert lines[0].startswith("DESIGN RULE")
    assert any(x.startswith("Masked + partial offload:") and ("ESTIMATED" in x or "MEASURED" in x) for x in lines)
    shares = {(r["gpu"], r["regime"], r["chain_length"]): r["gpu_time_share"]["value"]
              for r in real["operator_cost"]["rows"]}
    assert max(v for k, v in shares.items() if k[2] == 256) <= 0.0001
    assert max(v for k, v in shares.items() if k[2] == 1024) == pytest.approx(0.0004, abs=0.00005)


def test_printout_drops_the_old_decision_model_and_names_L(real):
    lines = rule.summary(real, game.ASSUMPTIONS)
    text = "\n".join(lines)
    assert "recomputed" not in text and "penalty = " not in text
    assert "L = 256" in lines[0]


def test_masked_paragraph_follows_the_data(real):
    import copy
    open_ = rule.masked_paragraph(real)
    assert "Open." in open_ and "masked-partial" in open_
    done = copy.deepcopy(real)
    for p in done["points"]:
        if p["mask_rounds"] and "H100" in p["gpu"]:
            p["masked_offload"] = "measured"
            p["source"] = "results/x.json"
    text = rule.masked_paragraph(done)
    assert "Measured." in text and "results/x.json" in text and "Tesla T4" in text
