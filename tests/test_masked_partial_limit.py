import json
import math

import numpy as np
import pytest

from neumann.masked_partial_limit import (
    crossing,
    hardware_reference,
    estimate_case,
    monotone_fit,
    percentile_with_censoring,
    render_limits,
)


def test_isotonic_least_squares_pools_only_decreases():
    assert np.allclose(monotone_fit([1.0, 1.4, 1.2, 3.0]), [1.0, 1.3, 1.3, 3.0])
    assert np.allclose(monotone_fit([3.0, 2.0, 1.0]), [2.0, 2.0, 2.0])


def test_local_crossing_does_not_fit_a_line_across_knee():
    shares = [0.0, 0.01, 0.02, 0.03]
    curve = monotone_fit([1.0, 1.0, 1.0, 3.0])
    estimate, bracket = crossing(shares, curve, 1.5)
    assert estimate == pytest.approx(0.0225)
    assert bracket == (2, 3)


def test_crossing_uses_right_edge_of_plateau():
    estimate, bracket = crossing([0, 0.01, 0.02, 0.03], [1, 1, 1, 2], 1)
    assert estimate == pytest.approx(0.02)
    assert bracket == (2, 3)


def test_crossings_outside_grid_are_censored_not_extrapolated():
    assert crossing([0, 0.01], [1, 2], 0.9) == (-math.inf, None)
    assert crossing([0, 0.01], [1, 2], 2.1) == (math.inf, None)


def test_percentiles_match_numpy_for_finite_values_and_preserve_censors():
    values = np.arange(1000)
    for percentile in (2.5, 97.5):
        expected = np.percentile(values, percentile, method="inverted_cdf")
        assert percentile_with_censoring(values, percentile) == pytest.approx(expected)
    assert percentile_with_censoring([-math.inf] * 50 + [1.0] * 950, 2.5) == -math.inf
    assert percentile_with_censoring([1.0] * 950 + [math.inf] * 50, 97.5) == math.inf
    assert percentile_with_censoring([-math.inf] * 500 + [math.inf] * 500, 97.5) == math.inf


def make_record(method, responses, share=None):
    record = dict(method=method, samples=[dict(response_ms=float(value)) for value in responses],
                  state_kind="kv", regime="bandwidth", mask_rounds=1, chains=8,
                  chain_length=256, gpu_uuid="synthetic", source_state_sha256="test")
    if method != "honest":
        record.update(host_fraction=share, gpu_mem_freed_bytes=int(10000 * share))
    return record


def synthetic_case(vary_honest=False):
    honest = np.full(200, 1.0)
    if vary_honest:
        honest[-3:] = [1.1, 1.2, 1.3]
    return [
        make_record("honest", honest),
        make_record("partial_offload", np.full(100, 0.9), 0.0),
        make_record("partial_offload", np.full(100, 1.0), 0.01),
        make_record("partial_offload", np.full(100, 1.2), 0.02),
        make_record("partial_offload", np.full(100, 1.5), 0.03),
    ]


def test_bootstrap_is_reproducible_and_recomputes_deadline():
    # Remove the zero-share baseline candidate for this test only, so honest resampling is visible.
    records = synthetic_case(vary_honest=True)
    records[1]["gpu_mem_freed_bytes"] = 1
    first = estimate_case(records, np.random.default_rng(123), 1000)
    second = estimate_case(records, np.random.default_rng(123), 1000)
    assert first == second
    row = first[0]
    assert row["ci95"][0]["share"] < row["ci95"][1]["share"]
    assert row["bootstrap_finite"] == 1000


def test_bootstrap_reselects_best_layout_instead_of_using_slowest():
    records = synthetic_case()
    records.append(make_record("partial_offload", np.full(100, 4.0), 0.01))
    rows = estimate_case(records, np.random.default_rng(1), 100)
    # The zero-share split-reader p99 is the fastest all-GPU baseline.
    assert rows[0]["deadline_ms"] == pytest.approx(0.9)
    assert rows[0]["estimate"]["share"] == pytest.approx(0.0)
    assert rows[1]["estimate"]["share"] == pytest.approx(0.005)


def test_censored_bootstrap_draws_are_not_dropped():
    records = synthetic_case()
    records[0]["samples"] = [dict(response_ms=0.8)] * 200
    row = estimate_case(records, np.random.default_rng(1), 1000)[0]
    assert row["estimate"]["status"] == "below_grid"
    assert row["bootstrap_below_grid"] == 1000
    assert all(bound["status"] == "below_grid" for bound in row["ci95"])


def test_censored_analysis_is_valid_json_and_report_explains_it():
    records = synthetic_case()
    records[0]["samples"] = [dict(response_ms=0.8)] * 200
    rows = estimate_case(records, np.random.default_rng(1), 100)
    analysis = dict(iterations=100, seed=1, rows=rows, physical_interpretation="Synthetic test.")
    json.dumps(analysis, allow_nan=False)
    report = "\n".join(render_limits(analysis))
    assert "below 0%" in report
    assert "conditional sampling intervals" in report
    assert "no extrapolation" in report


def test_hardware_reference_uses_saved_current_link_and_documented_encoding():
    result = dict(run_id="test", env=dict(
        nvidia_smi="GPU,driver,memory,clock,clock,5,16,4,8,power",
        gpu_theoretical_mem_bw_GBps=1000.0))
    reference = hardware_reference(result)
    assert reference["pcie_generation"] == 4
    assert reference["pcie_lanes"] == 8
    assert reference["ratio"] == pytest.approx((16 * 8 * 128 / 130 / 8) / 1000)
