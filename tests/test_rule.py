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


def test_serialized_transfer_estimate_is_bytes_over_bandwidth():
    # 1 ms at 64 GB/s moves 64 MB; C*L*item = 6.4 GB -> 1%
    estimate = rule.serialized_transfer_estimate(1.0, 64.0, 100_000, 1_000, 64)
    assert estimate == pytest.approx(0.01)
    assert rule.serialized_transfer_estimate(1e9, 64.0, 1, 1, 64) == 1.0
    assert rule.spec_bound(1.0, 64.0, 100_000, 1_000, 64) == estimate  # legacy numerical compatibility


def test_spot_check_catches_more_when_more_is_hidden():
    # This is the explicitly assumed scheduler scenario, not an observed forced-guessing result.
    assert rule.guessed_share(0.01, 0.01, 256) == 0.0
    small = rule.spot_check(0.011, 0.01, 256, 1, 1440)
    big = rule.spot_check(0.02, 0.01, 256, 1, 1440)
    assert 0 < small["catch_per_challenge"] < big["catch_per_challenge"] <= 1
    assert big["expected_hours_to_catch"] < small["expected_hours_to_catch"]
    assert rule.spot_check(0.02, 0.01, 256, 4, 1440)["catch_per_challenge"] > big["catch_per_challenge"]


def test_correct_committed_chains_have_no_spot_check_detection():
    for openings in (0, 1, 4, 100):
        correct = rule.spot_check_given_wrong_fraction(0.0, openings, 1440)
        assert correct["catch_per_challenge"] == 0.0
        assert correct["expected_challenges_to_catch"] is None
        assert correct["expected_hours_to_catch"] is None
    wrong = rule.spot_check_given_wrong_fraction(0.25, 4, 1440)
    assert wrong["catch_per_challenge"] == pytest.approx(1 - 0.75 ** 4)
    assert rule.spot_check_given_wrong_fraction(1.0, 0, 1440)["catch_per_challenge"] == 0.0
    assert rule.spot_check_given_wrong_fraction(1.0, 1, 1440)["catch_per_challenge"] == 1.0


@pytest.mark.parametrize("fraction,k,per_day", [(-0.1, 1, 1440), (1.1, 1, 1440), (0.5, -1, 1440),
                                              (0.5, 1.5, 1440), (0.5, 1, 0)])
def test_spot_check_requires_valid_sampling_assumptions(fraction, k, per_day):
    with pytest.raises(ValueError):
        rule.spot_check_given_wrong_fraction(fraction, k, per_day)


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
    # Deprecated names preserve numbers, but no computed transfer estimate is tagged as a physical spec bound.
    for p in real["points"]:
        assert p["offload_fit_statistic"] == "median"
        for loc in p["by_location"].values():
            for old, new in (("hideable_share_spec_bound", "hideable_share_serialized_transfer_estimate"),
                             ("exceeds_spec_bound", "exceeds_serialized_transfer_estimate"),
                             ("fleet_gpu_equivalents_spec_bound", "fleet_gpu_equivalents_serialized_transfer_estimate")):
                assert loc[old]["value"] == loc[new]["value"]
                assert loc[old]["tag"] == loc[new]["tag"] == "estimated"
                assert loc[old]["deprecated"] and loc[old]["replacement"] == new


def test_response_curve_crossing_does_not_establish_incorrect_chains(real):
    for p in real["points"]:
        sc = p["spot_check"]
        assert sc["example"]["tag"] == "assumed"
        scenario = sc["example"]["value"]
        assert not scenario["wrong_fraction_established"] and not scenario["security_bound"]
        assert sc["wrong_chain_share_lower_bound"]["value"] == 0.0
        assert not sc["detects_storage_location"]
        # A positive detection estimate is conditional on the scenario's assumed incorrect-chain fraction.
        conditional = rule.spot_check_given_wrong_fraction(
            scenario["wrong_chain_share"], sc["openings_per_challenge"]["value"], game.ASSUMPTIONS["challenges_per_day"])
        assert scenario["catch_per_challenge"] == conditional["catch_per_challenge"]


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
