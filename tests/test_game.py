import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pytest

from neumann import game, report

ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------- synthetic results

def _record(method, times, freed=0.0, family=None, chains=1280, L=256, R=0, stride=1, shard=None, **extra):
    t = np.asarray(times, dtype=float)
    q = dict(median=float(np.median(t)), p5=float(np.percentile(t, 5)), p95=float(np.percentile(t, 95)),
             p1=float(np.percentile(t, 1)), p99=float(np.percentile(t, 99)), mean=float(t.mean()),
             min=float(t.min()), max=float(t.max()), n=len(t))
    r = dict(method=method, family=family or ("honest" if method == "honest" else "compress"), state_kind="kv",
             model="m", state_bytes=1000, item_bytes=64, chains=chains, chain_length=L, mask_rounds=R,
             stride=stride, regime="latency", y_matches_honest=True, gpu_mem_freed_bytes=int(1000 * freed),
             gpu_mem_freed_fraction=freed, timing_ms=q, gpu_uuid="gpu-0", shard=shard or f"kv-{method}",
             samples=[dict(response_ms=float(x)) for x in t])
    r.update(extra)
    return r


def _honest(base=1.0, n=200, **kw):
    rng = np.random.default_rng(0)
    return _record("honest", base + rng.normal(0, 0.01, n).clip(-0.03, 0.03), shard="kv-honest", **kw)


def _cheat(method, offset, freed, n=30, base=1.0, **kw):
    rng = np.random.default_rng(1)
    return _record(method, base + offset + rng.normal(0, 0.01, n).clip(-0.03, 0.03), freed=freed, **kw)


def _result(records):
    return dict(run_id="synthetic", env=dict(gpu="Test GPU"), config=dict(partial_length=256), records=records)


# ---------------------------------------------------------------- statistics

def test_clopper_pearson_bounds():
    assert game.rate_lower(0, 30, 0.95) == 0.0
    assert game.rate_upper(30, 30, 0.95) == 1.0
    assert game.rate_upper(0, 30, 0.95) == pytest.approx(1 - 0.05 ** (1 / 30), rel=1e-6)
    assert game.rate_lower(30, 30, 0.95) == pytest.approx(0.05 ** (1 / 30), rel=1e-6)
    assert game.rate_lower(1, 30, 0.95) < 1 / 30 < game.rate_upper(1, 30, 0.95)


def test_detection_needs_a_higher_late_rate_than_honest():
    assert game.challenges_to_detect(0.01, 0.01, 1e-3, 0.9) == math.inf
    assert game.challenges_to_detect(0.005, 0.01, 1e-3, 0.9) == math.inf
    n_slow = game.challenges_to_detect(0.02, 0.01, 1e-3, 0.9)
    n_fast = game.challenges_to_detect(0.5, 0.01, 1e-3, 0.9)
    assert n_fast < n_slow < math.inf


def test_quantile_fallback_when_samples_absent():
    r = _cheat("compress_perread", 0.5, 0.25)
    t_samples, src = game.response_times(r)
    assert src == "samples"
    r.pop("samples")
    t_quant, src = game.response_times(r)
    assert src == "quantiles" and len(t_quant) == r["timing_ms"]["n"]
    assert t_quant.min() >= r["timing_ms"]["min"] and t_quant.max() <= r["timing_ms"]["max"]


# ---------------------------------------------------------------- the game's logic

A = game.ASSUMPTIONS


def test_cheat_that_always_beats_the_deadline_is_invisible():
    o = game.attack_outcome(np.array([0.5, 0.6]), 0.01, 1.0, 0.01, A)
    assert o["pays"] and o["path"] == "invisible"


def test_cheat_that_always_misses_is_deterred_by_timing_and_audits():
    o = game.attack_outcome(np.full(30, 2.0), 0.25, 1.0, 0.03, A)
    assert not o["pays"]
    assert o["audit_rate_needed"] <= A["max_audit_rate"]
    assert o["challenges_to_detect_late"] < 10


def test_rare_misses_hide_among_honest_late_answers():
    """One late run in 30 is below the honest late rate: answering late on a miss is undetectable."""
    t = np.r_[np.full(29, 0.9), 1.1]
    o = game.attack_outcome(t, 0.25, 1.0, 0.03, A)
    assert o["pays"] and o["path"] == "late"


def test_guessing_pays_when_audits_are_too_rare_for_the_penalty():
    rich = dict(A, gain_penalty_ratio=1e6)  # gain dwarfs the penalty
    assert game.attack_outcome(None, 1.0, 1.0, 0.01, rich)["pays"]
    assert not game.attack_outcome(None, 1.0, 1.0, 0.01, A)["pays"]


def test_u_star_sits_between_the_cheats_fastest_and_slowest_runs():
    cheat = _cheat("compress_cooperative", 0.3, 0.25)
    run = game.analyse(_result([_honest(), cheat]))
    (p,) = run["points"]
    edge = p["honest_edge_ms"]
    assert not p["cheating_pays_at_zero_uncertainty"]
    assert cheat["timing_ms"]["min"] - edge <= p["u_star_ms"] <= cheat["timing_ms"]["max"] - edge
    assert p["first_paying_attack"]["by"].startswith("compress_cooperative")
    curve = [c["max_freed_fraction"] for c in p["curve"]]
    assert curve == sorted(curve), "memory a cheater can free never shrinks as uncertainty grows"


def test_fast_partial_cheat_pays_at_zero_uncertainty():
    run = game.analyse(_result([_honest(), _cheat("compress_cooperative", 0.3, 0.25),
                                _cheat("partial_offload", -0.02, 0.01, family="partial", honest_fraction=0.99)]))
    (p,) = run["points"]
    assert p["cheating_pays_at_zero_uncertainty"] and p["u_star_ms"] == 0.0
    assert p["at_u"][0]["max_freed_fraction"] == pytest.approx(0.01)


def test_masked_point_reports_mask_cost_and_inferred_partial_offload():
    recs = [_honest(), _cheat("compress_cooperative", 0.3, 0.25),
            _cheat("partial_offload", 0.05, 0.01, family="partial", honest_fraction=0.99),
            _honest(R=1), _cheat("mask_regen_cooperative", 0.2, 0.25, R=1, family="mask"),
            dict(method="mask_throughput", family="mask", state_kind="kv", mask_rounds=1, mask_vs_hbm=1.5,
                 chains=None, chain_length=None, stride=None, model="m", state_bytes=1000, item_bytes=64)]
    run = game.analyse(_result(recs))
    masked = next(p for p in run["points"] if p["mask_rounds"] == 1)
    assert masked["cost"]["mask_keeps_up"] and masked["cost"]["mask_vs_hbm"] == 1.5
    inf = masked["with_inferred_partial_offload"]
    assert "NOT MEASURED" in inf["note"]
    assert inf["u_star_ms"] < masked["u_star_ms"]
    settings = {h["setting"] for h in run["headline"]}
    assert settings == {"unmasked", "mask R=1"}
    assert all("u_star_sensitivity" in h for h in run["headline"])


def test_blocked_analysis_is_passed_through():
    a, b = _honest(), _cheat("compress_cooperative", 0.3, 0.25)
    b["model"] = "other"  # incompatible challenge: report.annotate blocks the analysis
    run = game.analyse(_result([a, b]))
    assert run["blocked"] and run["points"] == []


def test_cli_writes_outputs_and_leaves_inputs_untouched(tmp_path):
    src = tmp_path / "synthetic.json"
    recs = [_honest(), _cheat("compress_cooperative", 0.3, 0.25), _honest(R=1),
            _cheat("mask_regen_cooperative", 0.2, 0.25, R=1, family="mask")]
    src.write_text(json.dumps(_result(recs)))
    before = hashlib.sha256(src.read_bytes()).hexdigest()
    out = tmp_path / "out"
    out.mkdir()
    runs, lines = game.main([str(src), "--out", str(out), "--challenges-per-day", "100"])
    assert hashlib.sha256(src.read_bytes()).hexdigest() == before
    for name in ("game_latest.json", "game_latest.png", "game_synthetic.json", "game_synthetic.png"):
        assert (out / name).exists(), name
    doc = json.loads((out / "game_latest.json").read_text())
    assert doc["assumptions"]["challenges_per_day"]["value"] == 100
    assert doc["summary"] == lines and 1 <= len(lines) <= 10
    assert "tested" in doc["caveat"]


# ---------------------------------------------------------------- the committed results

@pytest.fixture(scope="module")
def t4():
    path = ROOT / "results" / "20261205T022901106322Z_Tesla-T4_t4_sharded14.json"  # the T4 headline sweep (latest.json now points at H100)
    if not path.exists():
        pytest.skip("no T4 headline results file")
    res = json.loads(path.read_text())
    run = game.analyse(res)
    run["verdicts"] = game.verdicts(run)
    return res, run


def test_real_run_agrees_with_report_cheat_budget(t4):
    """If report.py finds a cheat whose p95 fits the bare deadline, the game must say cheating pays at u = 0."""
    res, run = t4
    budgets = report.annotate(json.loads(json.dumps(res)))["analysis"]["cheat_budget"]
    points = {(p["state_kind"], p["chains"], p["chain_length"], p["mask_rounds"]): p for p in run["points"]}
    checked = 0
    for b in budgets:
        row = next(r for r in b["rows"] if r["slack"] == 0.0 and r["net_ms"] == 0.0)
        p = points.get((b["state_kind"], b["chains"], b["chain_length"], b["mask_rounds"]))
        if p and row["max_freed_fraction"] > 0:
            assert p["cheating_pays_at_zero_uncertainty"], b
            checked += 1
    assert checked > 0


def test_real_run_summary_and_headline(t4):
    _, run = t4
    assert run["headline"] and run["verdicts"]
    assert all(h["u_star_ms"] is not None for h in run["headline"])
    assert all(v.endswith("under the stated assumptions.") or v.endswith("no verdict.") for v in run["verdicts"])
    # T4 KV unmasked: the 1% offload that sets u* ran on a different physical GPU, within drift: no verdict.
    # (T4 weights unmasked: the same cheat ran on the honest edge's own GPU, so its verdict stands.)
    fragile = {(h["state_kind"], h["regime"]) for h in run["headline"] if h["fragile"]}
    assert fragile == {("kv", "latency"), ("kv", "bandwidth")}
    lines = game.slide_summary([run], game.ASSUMPTIONS)
    assert len(lines) <= 10
    assert all(p["timing_source"] == "samples" for p in run["points"])


def test_masked_offload_switches_from_estimated_to_measured_when_measured():
    """Once a partial offload of masked state is in the results file, the inferred estimate is dropped."""
    hon = _honest(R=1)
    base = [_honest(), _cheat("partial_offload", 0.05, 0.01, family="partial", honest_fraction=0.99)]
    masked = [hon, _cheat("mask_regen_cooperative", 0.2, 0.25, family="mask", R=1)]
    p = {x["mask_rounds"]: x for x in game.analyse(_result(base + masked))["points"]}[1]
    assert p["masked_offload"].startswith("open") and "with_inferred_partial_offload" in p
    measured = masked + [_cheat("partial_offload", 0.05, 0.01, family="partial", honest_fraction=0.99, R=1)]
    p = {x["mask_rounds"]: x for x in game.analyse(_result(base + measured))["points"]}[1]
    assert p["masked_offload"] == "measured" and "with_inferred_partial_offload" not in p
    assert p["u_star_ms"] < 0.2


def test_fragile_point_gets_no_verdict():
    res = _result([_honest(), _cheat("partial_offload", -0.005, 0.01, family="partial", honest_fraction=0.99,
                                     gpu_uuid="gpu-1")])
    res["sharded"] = {"note": "test"}
    run = game.analyse(res)
    assert run["points"][0]["fragile"]
    res["sharded"] = None
    assert game.analyse(res)["points"][0]["fragile"] is None


def test_fill_readme_replaces_only_the_marked_block(tmp_path):
    p = tmp_path / "R.md"
    start, end = game.README_MARKERS
    p.write_text(f"before\n{start}\nold\n{end}\nafter\n")
    game.fill_readme(p, ["line one", "line two"])
    text = p.read_text()
    assert text.startswith("before\n") and text.endswith("after\n")
    assert "old" not in text and "line one\nline two" in text


def test_fill_readme_also_fills_the_masked_paragraph(tmp_path):
    p = tmp_path / "R.md"
    (a, b), (c, d) = game.README_MARKERS, game.MASKED_MARKERS
    p.write_text(f"{a}\nold\n{b}\nmid\n{c}\nold masked\n{d}\nend\n")
    game.fill_readme(p, ["x"], "new masked")
    text = p.read_text()
    assert "old" not in text and "new masked" in text and "mid" in text and text.endswith("end\n")


def test_discover_picks_whole_sweeps_regardless_of_latest(tmp_path):
    """Newest complete T4 and H100 sweeps, not repairs, quick runs or targeted files that sort ahead by name."""
    from neumann import game

    def write(name, records=(), complete=True, only="", quick=False):
        (tmp_path / name).write_text(json.dumps(dict(records=list(records), quick=quick, sharded=dict(complete=complete),
                                                     sweep_manifest=dict(only=only))))

    write("20261205T0229Z_Tesla-T4_t4_sharded14.json")
    write("20261205T1042Z_Tesla-T4_t4_sharded2.json", only="kv-cpu,weights-cpu")
    write("20261205T0228Z_H100-80GB-HBM3_h100_sharded14.json")
    write("20261205T0300Z_H100-80GB-HBM3_h100_quick_sharded12.json", quick=True)
    write("20261205_H100_masked-partial-small-shares.json",
          records=[dict(method=game.INFERRED, mask_rounds=1)], complete=False, only=None)
    (tmp_path / "latest.json").write_text((tmp_path / "20261205T0228Z_H100-80GB-HBM3_h100_sharded14.json").read_text())
    names = [p.name for p in game.discover(tmp_path)]
    assert names == ["20261205T0229Z_Tesla-T4_t4_sharded14.json", "20261205T0228Z_H100-80GB-HBM3_h100_sharded14.json",
                     "20261205_H100_masked-partial-small-shares.json"]


def test_discover_skips_superseded_single_gpu_dense_runs():
    from neumann.game import SUPERSEDED, discover

    assert not {path.name for path in discover()} & SUPERSEDED
