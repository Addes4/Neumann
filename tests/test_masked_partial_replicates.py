import numpy as np

from neumann.masked_partial_replicates import container_rows, crossing


def test_crossing_interpolates_raw_points_and_flags_noise():
    shares = [0.0, 0.01, 0.02, 0.03]
    found = crossing(shares, [2.5, 3.6, 2.6, 3.6], 3.1)
    assert found["status"] == "finite"
    assert np.isclose(found["share"], 0.025)
    assert found["isolated_fails"] == 1
    assert found["first_fail"] == 0.01
    assert crossing(shares, [3.2, 3.3, 3.4, 3.5], 3.1)["status"] == "below_grid"
    assert crossing(shares, [2.5, 2.6, 2.7, 2.8], 3.1)["status"] == "above_grid"


def _record(method, share, times, paired=None):
    samples = [dict(response_ms=t, paired_honest_ms=(paired[i] if paired else None)) for i, t in enumerate(times)]
    return dict(state_kind="kv", regime="bandwidth", mask_rounds=1, gpu_uuid="GPU-x", method=method,
                host_fraction=share, chains=1000, chain_length=100, item_bytes=64, samples=samples,
                timing_ms=dict(median=float(np.median(times)), p95=float(np.percentile(times, 95)),
                               p99=float(np.percentile(times, 99))))


def test_formula_knee_and_interference_on_synthetic_container():
    honest = [1.0] * 100
    # Host-bound line t = 100 * share ms: knee at 1%; 0.5% has 30% slow cheater runs but clean honest runs.
    noisy = [1.0] * 70 + [2.0] * 30
    records = [_record("honest", None, honest),
               _record("partial_offload", 0.0, [1.0] * 100, honest),
               _record("partial_offload", 0.005, noisy, honest),
               _record("partial_offload", 0.02, [2.0] * 100, honest),
               _record("partial_offload", 0.03, [3.0] * 100, honest)]
    result = dict(run_id="r", env=dict(gpu="NVIDIA H100 80GB HBM3", host={}), host_probes=[], records=records)
    (row,) = container_rows(result, "x.json")
    assert np.isclose(row["formula_knee"], 0.01)
    assert np.isclose(row["host_path_GBps"], 1000 * 100 * 64 / 0.1 / 1e9)
    assert [item["share"] for item in row["interference"]] == [0.005]
    assert row["crossings"]["0.05"]["p95"]["first_fail"] == 0.005
    assert row["crossings"]["0.05"]["p95"]["last_pass"] == 0.0
