"""Estimate masked-partial deadline crossings from saved samples, without GPU work."""

import argparse
import csv
import hashlib
import json
import math
import shlex
from collections import defaultdict
from pathlib import Path

import numpy as np


SLACKS = (0.0, 0.05, 0.5)
METHOD = "equal-weight isotonic LS + adjacent-knot linear interpolation"


def monotone_fit(values):
    """Pool adjacent decreasing blocks: least squares, equal weight per share."""
    blocks = []
    for index, value in enumerate(values):
        blocks.append(dict(start=index, stop=index + 1, total=float(value), count=1))
        while len(blocks) >= 2:
            left, right = blocks[-2:]
            if left["total"] / left["count"] <= right["total"] / right["count"]:
                break
            blocks[-2:] = [dict(start=left["start"], stop=right["stop"],
                               total=left["total"] + right["total"],
                               count=left["count"] + right["count"])]
    fitted = np.empty(len(values), dtype=float)
    for block in blocks:
        fitted[block["start"]:block["stop"]] = block["total"] / block["count"]
    return fitted


def crossing(shares, fitted, deadline):
    """Return a crossing or an explicit left/right censor; never extrapolate."""
    if deadline < fitted[0]:
        return -math.inf, None
    if deadline >= fitted[-1]:
        return math.inf, None
    upper = int(np.searchsorted(fitted, deadline, side="right"))
    lower = upper - 1
    fraction = (deadline - fitted[lower]) / (fitted[upper] - fitted[lower])
    estimate = shares[lower] + fraction * (shares[upper] - shares[lower])
    return float(estimate), (lower, upper)


def percentile_with_censoring(values, percentile):
    """Empirical inverse-CDF percentile keeps censored order statistics intact."""
    return float(np.percentile(values, percentile, method="inverted_cdf"))


def sample_percentiles(record, rng, iterations):
    samples = np.array([sample["response_ms"] for sample in record["samples"]])
    observed = np.percentile(samples, [95, 99])
    indices = rng.integers(0, samples.size, size=(iterations, samples.size))
    resampled = np.percentile(samples[indices], [95, 99], axis=1)
    return observed, resampled


def encode_bound(value, shares):
    if value == -math.inf:
        return dict(status="below_grid", share=None, boundary=float(shares[0]))
    if value == math.inf:
        return dict(status="above_grid", share=None, boundary=float(shares[-1]))
    return dict(status="finite", share=float(value), boundary=None)


def estimate_case(records, rng, iterations):
    shares = sorted({record["host_fraction"] for record in records if record["method"] != "honest"})
    assert shares[0] == 0, "a zero-host-share control is required"
    point_curves = defaultdict(list)
    bootstrap_curves = defaultdict(list)
    honest_points = []
    honest_bootstraps = []
    for record in records:
        observed, resampled = sample_percentiles(record, rng, iterations)
        is_control = (record["method"] == "partial_offload" and record["host_fraction"] == 0
                      and record["gpu_mem_freed_bytes"] == 0)
        if record["method"] == "honest" or is_control:
            assert len(record["samples"]) >= 100
            honest_points.append(observed[1])
            honest_bootstraps.append(resampled[1])
        if record["method"] != "honest":
            point_curves[record["host_fraction"]].append(observed[0])
            bootstrap_curves[record["host_fraction"]].append(resampled[0])
    deadline = float(np.min(honest_points))
    deadlines_bootstrap = np.min(honest_bootstraps, axis=0)
    raw_curve = np.array([min(point_curves[share]) for share in shares])
    fitted = monotone_fit(raw_curve)
    sampled_curves = np.column_stack([
        np.min(bootstrap_curves[share], axis=0) for share in shares])
    sampled_fits = np.array([monotone_fit(curve) for curve in sampled_curves])
    rows = []
    first = records[0]
    for slack in SLACKS:
        estimate, bracket = crossing(shares, fitted, deadline + slack)
        bootstrap_estimates = np.array([
            crossing(shares, curve, honest_deadline + slack)[0]
            for curve, honest_deadline in zip(sampled_fits, deadlines_bootstrap, strict=True)])
        lower = percentile_with_censoring(bootstrap_estimates, 2.5)
        upper = percentile_with_censoring(bootstrap_estimates, 97.5)
        bracket_shares = None
        raw_straddles = None
        if bracket is not None:
            left, right = bracket
            bracket_shares = [shares[left], shares[right]]
            raw_straddles = bool(raw_curve[left] <= deadline + slack < raw_curve[right])
        rows.append(dict(
            state_kind=first["state_kind"], regime=first["regime"], mask_rounds=first["mask_rounds"],
            chains=first["chains"], chain_length=first["chain_length"],
            gpu_uuid=first["gpu_uuid"], source_state_sha256=first["source_state_sha256"],
            slack_ms=slack, deadline_ms=deadline + slack, estimate=encode_bound(estimate, shares),
            ci95=[encode_bound(lower, shares), encode_bound(upper, shares)],
            measured_knot_bracket=bracket_shares, raw_bracket_straddles=raw_straddles,
            bootstrap_below_grid=int(np.sum(bootstrap_estimates == -math.inf)),
            bootstrap_above_grid=int(np.sum(bootstrap_estimates == math.inf)),
            bootstrap_finite=int(np.sum(np.isfinite(bootstrap_estimates))),
            method=METHOD, shares=shares, best_layout_p95_ms=raw_curve.tolist(),
            fitted_p95_ms=fitted.tolist(),
            max_isotonic_adjustment_ms=float(np.max(np.abs(fitted - raw_curve)))))
    return rows


def hardware_reference(result):
    env = result["env"]
    fields = next(csv.reader([env.get("nvidia_smi") or ""]))
    if len(fields) < 9 or not env.get("gpu_theoretical_mem_bw_GBps"):
        return None
    generation = int(fields[7])
    lanes = int(fields[8])
    transfers = {3: 8, 4: 16, 5: 32}.get(generation)
    if transfers is None:
        return None
    # PCIe Gen3–5 use 128b/130b encoding; protocol overhead is not deducted.
    pcie_gbps = transfers * lanes * (128 / 130) / 8
    hbm_gbps = env["gpu_theoretical_mem_bw_GBps"]
    return dict(source_run_id=result["run_id"], pcie_generation=generation, pcie_lanes=lanes,
                theoretical_one_way_pcie_GBps=pcie_gbps, theoretical_hbm_GBps=hbm_gbps,
                ratio=pcie_gbps / hbm_gbps)


def physical_interpretation(rows, references):
    crossings = [row["estimate"]["share"] for row in rows
                 if row["regime"] == "bandwidth" and row["slack_ms"] == 0.05
                 and row["estimate"]["status"] == "finite"]
    if crossings and references:
        ratios = [reference["ratio"] for reference in references]
        ratio_text = f"{100 * min(ratios):.3f}%"
        if not np.isclose(min(ratios), max(ratios)):
            ratio_text += f"–{100 * max(ratios):.3f}%"
        return (
            f"At D+0.05 ms the fitted bandwidth limits span {100 * min(crossings):.3f}%–"
            f"{100 * max(crossings):.3f}%, compared with a saved-specification one-way PCIe/HBM "
            f"rate ratio of {ratio_text}; "
            "the percent-scale limits are consistent with a host-link/cache bottleneck, "
            "but this is not a measurement of achieved PCIe bandwidth or proof of a universal ratio rule.")
    return ("Already-masked host bytes require no online mask regeneration; this experiment tests "
            "memory placement and access costs, not a challenge-time masking cost.")


def compare_reference(analysis, reference):
    """Diagnose cross-run changes, without adding reference samples to any fit."""
    from scripts.report_masked_partial import deadline_baseline, share_boundaries

    comparisons = []
    for row in analysis["rows"]:
        records = [record for record in reference["records"]
                   if record["state_kind"] == row["state_kind"] and record["regime"] == row["regime"]
                   and record["mask_rounds"] == row["mask_rounds"]
                   and record["chains"] == row["chains"] and record["chain_length"] == row["chain_length"]]
        if not records or row["estimate"]["status"] != "finite":
            continue
        deadline = deadline_baseline(records)["timing_ms"]["p99"] + row["slack_ms"]
        boundary = share_boundaries(records, deadline)
        lower = boundary["largest_pass"]
        if lower is None and boundary["control_passes"]:
            lower = 0.0
        upper = boundary["next_fail"]
        if lower == 0.0:
            upper = boundary["first_fail"]
        if lower is None or upper is None:
            continue
        estimate = row["estimate"]["share"]
        comparisons.append(dict(
            state_kind=row["state_kind"], regime=row["regime"], mask_rounds=row["mask_rounds"],
            slack_ms=row["slack_ms"], reference_bracket=[lower, upper], estimate=estimate,
            outside_reference_bracket=bool(estimate < lower or estimate > upper)))
    return comparisons


def analyze_results(results, paths, iterations=1000, seed=20261205):
    rng = np.random.default_rng(seed)
    rows = []
    for result in results:
        groups = defaultdict(list)
        for record in result["records"]:
            key = (record["state_kind"], record["regime"], record["mask_rounds"],
                   record["chains"], record["chain_length"])
            groups[key].append(record)
        for key, records in sorted(groups.items()):
            uuids = {record["gpu_uuid"] for record in records}
            assert len(uuids) == 1, "do not pool different GPUs in one fit"
            case_rows = estimate_case(records, rng, iterations)
            for row in case_rows:
                row["source_run_id"] = result["run_id"]
            rows.extend(case_rows)
    references = []
    for result in results:
        reference = hardware_reference(result)
        if reference is not None:
            references.append(reference)
    return dict(
        schema_version=1, analysis="masked-partial-limit", iterations=iterations, seed=seed,
        method=METHOD, numpy_version=np.__version__, ci_percentile_method="inverted_cdf",
        analysis_code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        source_sha256={str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in paths},
        hardware_references=references, physical_interpretation=physical_interpretation(rows, references),
        rows=rows)


def format_bound(bound):
    if bound["status"] == "finite":
        return f"{100 * bound['share']:.3f}%"
    if bound["status"] == "below_grid":
        return f"below {100 * bound['boundary']:g}% (zero-share misses)"
    return f"≥{100 * bound['boundary']:g}% (upper limit unmeasured)"


def render_limits(analysis):
    lines = ["## Dense-grid limit estimates with bootstrap uncertainty", ""]
    if "_artifact_path" in analysis:
        lines.append(f"Generated analysis: `{analysis['_artifact_path']}` "
                     f"(SHA-256 `{analysis['_artifact_sha256']}`).")
        lines.append("")
    lines += [
        "**s\\* is a model-based crossing estimate, not an exactly known physical limit.** "
        "Dense bandwidth and latency runs are fitted separately, using only each run's own GPU "
        "and baseline; no earlier run is pooled into the fit. The crossing concerns the tested "
        "reader/layout envelope, not an upper bound against better attacks.", "",
        f"Method: {METHOD}. Equal-weight pool-adjacent-violators regression projects the measurements "
        "onto a non-decreasing curve; this is a model adjustment, not a change to the raw data. "
        "The crossing is linearly interpolated only between adjacent "
        "fitted knots at measured shares. There is no global straight-line fit across the bandwidth "
        "knee, and no extrapolation beyond the measured grid.", "",
        f"Bootstrap: {analysis['iterations']} replicates, seed {analysis['seed']}. Independently "
        "resample the saved responses within every layout/share and honest record, reselect the "
        "best layout's p95 at every share, recompute D as the minimum all-GPU p99, refit, and recross "
        "each deadline. A zero-share control's same bootstrap draw supplies its p95 and baseline p99. "
        "Intervals are the 2.5th/97.5th empirical inverse-CDF percentiles, retaining left/right-censored "
        "order statistics rather than discarding them or interpolating infinities. "
        "These are conditional sampling intervals, not uncertainty "
        "over hardware, thermal drift, model choice, or serial correlation.", "",
        "| case | deadline | s* | bootstrap 95% CI | measured knot bracket | method |",
        "|---|---|---:|---|---|---|"]
    for row in analysis["rows"]:
        case = f"{row['state_kind']}, {row['regime']}, R={row['mask_rounds']}"
        bracket = row["measured_knot_bracket"]
        bracket_text = "not bracketed"
        method = "isotonic + local linear"
        if bracket is not None:
            bracket_text = f"{100 * bracket[0]:g}%–{100 * bracket[1]:g}%"
            if not row["raw_bracket_straddles"]:
                method += "; isotonic-adjusted bracket"
        confidence = f"{format_bound(row['ci95'][0])} to {format_bound(row['ci95'][1])}"
        lines.append(f"| {case} | D+{row['slack_ms']:g} ms | {format_bound(row['estimate'])} "
                     f"| {confidence} | {bracket_text} | {method} |")
    largest_adjustment = max(row["max_isotonic_adjustment_ms"] for row in analysis["rows"])
    lines += [
        "", "The bracket lists the adjacent **measured shares** used as fitted knots; if pooling "
        "changed whether the raw endpoints straddle the deadline, the method column says so. "
        "The displayed bracket belongs to the point estimate; bootstrap replicates may cross "
        "in different intervals. "
        "A narrow bootstrap interval inside a wide knot bracket does not resolve the unmeasured "
        "curve shape; interpolation-model uncertainty is not included. "
        "“Below 0%” means even the fitted zero-offload split-reader control misses D, not that a "
        "negative physical host share exists. Such cases have no identified positive crossing.", ""]
    lines += [f"The maximum isotonic adjustment is {largest_adjustment:.6f} ms; original and fitted "
              "p95 curves are both retained in the analysis JSON.", ""]
    lines += [f"**Physical interpretation:** {analysis['physical_interpretation']}", ""]
    comparisons = analysis.get("reference_comparisons", [])
    if comparisons:
        outside = [comparison for comparison in comparisons if comparison["outside_reference_bracket"]]
        lines += [
            f"**Cross-run stability check:** {len(outside)} of {len(comparisons)} finite dense estimates "
            "fall outside the corresponding run-3 measured brackets. Each run recalibrates D on "
            "its own GPU; these comparisons are diagnostics, not pooled estimates. Bootstrap "
            "intervals quantify within-run sample uncertainty and must not be mistaken for error "
            "bars covering this between-run variation. Per-case comparisons are saved in the analysis JSON.", ""]
    if "_artifact_path" in analysis:
        command = ["python", "-m", "neumann.masked_partial_limit", *analysis["source_sha256"]]
        for reference_path in analysis.get("reference_sha256", {}):
            command += ["--reference", reference_path]
        command += ["--iterations", str(analysis["iterations"]), "--seed", str(analysis["seed"]),
                    "--out", analysis["_artifact_path"]]
        lines += [f"Regenerate the analysis with `{shlex.join(command)}`.", ""]
    return lines


def main(argv=None):
    from scripts.report_masked_partial import audit_result

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", nargs="+", type=Path)
    parser.add_argument("--iterations", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=20261205)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--reference", type=Path, help="optional prior run for a non-pooled stability diagnostic")
    arguments = parser.parse_args(argv)
    if arguments.iterations < 1:
        parser.error("--iterations must be positive")
    results = [json.loads(path.read_text()) for path in arguments.results]
    for result in results:
        audit_result(result)
    analysis = analyze_results(results, arguments.results, arguments.iterations, arguments.seed)
    if arguments.reference:
        reference = json.loads(arguments.reference.read_text())
        audit_result(reference)
        analysis["reference_sha256"] = {
            str(arguments.reference): hashlib.sha256(arguments.reference.read_bytes()).hexdigest()}
        analysis["reference_comparisons"] = compare_reference(analysis, reference)
    arguments.out.parent.mkdir(parents=True, exist_ok=True)
    arguments.out.write_text(json.dumps(analysis, indent=1, allow_nan=False) + "\n")
    print("wrote", arguments.out, "with", len(analysis["rows"]), "case/deadline estimates")


if __name__ == "__main__":
    main()
