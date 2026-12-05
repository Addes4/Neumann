"""Synthetic review checks; fixture timings are not experimental results."""

import copy

import pytest

from scripts.review_drift import drift_points, long_windows, main, sensitivity


def record(method="honest", **changes):
    result = dict(method=method, family="honest", state_kind="kv", chains=100,
                  chain_length=256, mask_rounds=0, stride=1, honest_fraction=None,
                  gpu_mem_freed_bytes=0, y_matches_honest=True,
                  timing_ms=dict(median=10.0, p5=9.0, p95=10.0, p99=10.0, n=200),
                  honest_paired_ms=None, shard="kv-honest")
    result.update(changes)
    return result


def attack(**changes):
    result = record("compress_perread", family="compress", gpu_mem_freed_bytes=100,
                    honest_paired_ms=dict(median=10.2),
                    timing_ms=dict(median=12.0, p5=10.6, p95=13.0, p99=13.0, n=30),
                    shard="kv-compress")
    result.update(changes)
    return result


def run(records):
    return dict(records=records, config=dict(partial_length=256),
                analysis=dict(rtt_ms_assumed=0.5))


def test_fragility_screen_is_not_drift_correction():
    source = run([record(), attack()])
    original = copy.deepcopy(source)
    row = long_windows(source)[0]
    assert row["gap_ms"] == pytest.approx(0.6)
    assert row["excess_ms"] == pytest.approx(0.1)
    assert row["drift"] == pytest.approx(0.02)
    assert row["perturbation_ms"] == pytest.approx(0.5)
    assert row["remaining_ms"] == pytest.approx(-0.4)
    assert row["status"] == "threshold fragile"
    assert source == original
    source["records"][1]["honest_paired_ms"]["median"] = 50
    changed = long_windows(source)[0]
    assert changed["gap_ms"] == row["gap_ms"]
    assert changed["remaining_ms"] == row["remaining_ms"]


@pytest.mark.parametrize("gap,status", [
    (0.5, "no window at network assumption"),
    (1.0, "threshold fragile"),
    (1.1, "survives screen"),
])
def test_screen_boundaries(gap, status):
    assert sensitivity(gap, 10, 0.5, 0.05)["status"] == status


def test_excludes_overhead_short_masked_invalid_calibration_and_retained_raw():
    excluded = [
        attack(chain_length=0),
        attack(chain_length=16),
        attack(mask_rounds=4),
        attack(y_matches_honest=False),
        attack(method="gather_ceiling", family="calibration"),
        attack(method="mask_throughput", family="calibration"),
        attack(gpu_mem_freed_bytes=0),
        attack(method="partial_compress", family="partial", honest_fraction=0.5),
    ]
    for candidate in excluded:
        candidate["timing_ms"]["p5"] = 0
    honest = [record(chain_length=0), record(chain_length=16),
              record(mask_rounds=4), record()]
    rows = long_windows(run(honest + excluded + [attack()]))
    assert len(rows) == 1
    assert rows[0]["strongest"]["method"] == "compress_perread"
    assert rows[0]["gap_ms"] == pytest.approx(0.6)


def test_edge_layout_is_separate_from_stride_one_drift_and_primary_selection():
    primary = record()
    duplicate = record(shard="kv-partial", timing_ms=dict(
        median=1.0, p5=1.0, p95=1.0, p99=1.0, n=200))
    cooperative = record(stride=4, timing_ms=dict(
        median=5.0, p5=5.0, p95=5.0, p99=5.0, n=200))
    cheat = attack(stride=4)
    source = run([duplicate, primary, cooperative, cheat])
    row = long_windows(source)[0]
    assert row["baseline"] is cooperative
    assert row["gap_ms"] == pytest.approx(5.6)
    assert row["drift"] == pytest.approx(0.02)
    assert drift_points(source)[0]["baseline"] is primary


def test_drift_ranks_absolute_values_and_excludes_missing_or_invalid_pairs():
    source = run([
        record(), record(chain_length=0),
        attack(chain_length=0, honest_paired_ms=dict(median=30)),
        attack(honest_paired_ms=dict(median=7)),
        attack(honest_paired_ms=None),
        attack(y_matches_honest=False, honest_paired_ms=dict(median=100)),
        attack(method="gather_ceiling", family="calibration",
               honest_paired_ms=dict(median=100)),
    ])
    points = drift_points(source)
    assert len(points) == 2
    assert points[0]["record"]["chain_length"] == 0
    assert points[1]["drift"] == pytest.approx(-0.3)


def test_zero_retained_raw_fraction_is_a_full_cheat():
    cheat = attack(method="partial_compress", family="partial", honest_fraction=0.0)
    rows = long_windows(run([record(), cheat]))
    assert rows[0]["strongest"] is cheat


@pytest.mark.parametrize("target", ["source", "results"])
def test_cli_refuses_to_overwrite_sources_or_results(tmp_path, monkeypatch, target):
    source = tmp_path / "source.json"
    source.write_text("immutable fixture")
    if target == "source":
        output = source
    else:
        results = tmp_path / "results"
        results.mkdir()
        output = results / "review.md"
        output.write_text("immutable result")
    original = output.read_bytes()
    monkeypatch.setattr("sys.argv", [
        "review_drift.py", str(source), "--out", str(output)])
    with pytest.raises(SystemExit) as error:
        main()
    assert error.value.code == 2
    assert output.read_bytes() == original
