"""Read saved runs and write a diagnostic-only drift/sensitivity review."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import shlex
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from neumann.report import NOT_PROVERS, _drift, _k, _label, honest_edge, honest_records, is_full_cheat


def honest_baselines(records):
    """Keep the report's designated records, separately selecting edge and drift layouts."""
    edges = {}
    stride_one = {}
    for record in honest_records(records):
        key = _k(record)
        if record["stride"] == 1:
            stride_one[key] = record
        if key not in edges or honest_edge(record)[0] < honest_edge(edges[key])[0]:
            edges[key] = record
    return edges, stride_one


def drift_points(result):
    """Paired honest runs use stride one, regardless of the attack's own layout."""
    _, stride_one = honest_baselines(result["records"])
    points = []
    for record in result["records"]:
        if record["method"] == "honest" or record["method"] in NOT_PROVERS:
            continue
        if record.get("y_matches_honest") is not True:
            continue
        baseline = stride_one.get(_k(record))
        drift = _drift(record, baseline).get("honest_drift")
        if drift is not None:
            points.append(dict(record=record, baseline=baseline, drift=drift))
    return sorted(points, key=lambda point: abs(point["drift"]), reverse=True)


def sensitivity(gap, honest_edge_ms, uncertainty_ms, fraction):
    """An illustrative adverse edge perturbation, never an empirical correction."""
    excess = gap - uncertainty_ms
    perturbation = fraction * honest_edge_ms
    remaining = excess - perturbation
    if excess <= 0:
        status = "no window at network assumption"
    elif remaining <= 0:
        status = "threshold fragile"
    else:
        status = "survives screen"
    return dict(excess_ms=excess, perturbation_ms=perturbation,
                remaining_ms=remaining, status=status)


def long_windows(result, fraction=0.05):
    edges, stride_one = honest_baselines(result["records"])
    uncertainty = result["analysis"]["rtt_ms_assumed"]
    rows = []
    for key, baseline in sorted(edges.items()):
        if key[3] or key[2] == 0 or key[2] < result["config"]["partial_length"]:
            continue
        candidates = []
        for record in result["records"]:
            if _k(record) != key or record.get("y_matches_honest") is not True:
                continue
            if is_full_cheat(record):
                candidates.append(record)
        if not candidates:
            continue
        strongest = min(candidates, key=lambda record: record["timing_ms"]["p5"])
        edge = honest_edge(baseline)[0]
        gap = strongest["timing_ms"]["p5"] - edge
        drift = _drift(strongest, stride_one.get(key)).get("honest_drift")
        rows.append(dict(key=key, baseline=baseline, strongest=strongest,
                         edge_ms=edge, gap_ms=gap, drift=drift,
                         **sensitivity(gap, edge, uncertainty, fraction)))
    return rows


def clocks(record):
    snapshot = record.get("gpu_state_after")
    if not snapshot:
        return "unavailable"
    return " / ".join(part.strip() for part in snapshot.split(",")[:2])


def percent(value):
    if value is None:
        return "unavailable"
    return f"{value:+.2%}"


def point_label(record):
    return (f"{record['state_kind']} / {record['chains']} / "
            f"{record['chain_length']} / {record.get('mask_rounds') or 0}")


def drift_table(result):
    points = drift_points(result)
    length = result["config"]["partial_length"]
    groups = [
        ("largest overall", points[:3]),
        ("host overhead", [point for point in points if point["record"]["chain_length"] == 0][:1]),
        ("long unmasked", [point for point in points
                           if point["record"]["chain_length"] >= length
                           and not point["record"].get("mask_rounds")][:2]),
        ("long masked", [point for point in points
                         if point["record"]["chain_length"] >= length
                         and point["record"].get("mask_rounds")][:2]),
    ]
    lines = [
        "| selection | attack (layout/parameters) | state / C / L / R | paired honest ms | designated honest ms | drift | post-point SM / memory clocks | baseline post-point clocks |",
        "|---|---|---|---:|---:|---:|---|---|",
    ]
    for label, selected in groups:
        for point in selected:
            record = point["record"]
            baseline = point["baseline"]
            lines.append(
                f"| {label} | {_label(record)} | {point_label(record)} | "
                f"{record['honest_paired_ms']['median']:.6f} | "
                f"{baseline['timing_ms']['median']:.6f} | {percent(point['drift'])} | "
                f"{clocks(record)} | {clocks(baseline)} |")
    return lines


def window_table(rows):
    lines = [
        "| state / C / L / R | regime | strongest tested full cheat | honest edge ms (stride) | gap ms | gap − assumed network ms | matched stride-one drift | illustrative perturbation ms | illustrative remaining ms | screen |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for row in rows:
        record = row["strongest"]
        lines.append(
            f"| {point_label(record)} | {record.get('regime') or 'unknown'} | {_label(record)} | "
            f"{row['edge_ms']:.6f} (s{row['baseline']['stride']}) | {row['gap_ms']:.6f} | "
            f"{row['excess_ms']:+.6f} | {percent(row['drift'])} | "
            f"{row['perturbation_ms']:.6f} | {row['remaining_ms']:+.6f} | {row['status']} |")
    return lines


def fragile_notes(rows):
    lines = []
    for row in rows:
        record = row["strongest"]
        if (row["status"] != "threshold fragile" or record["state_kind"] != "kv"
                or record.get("regime") != "bandwidth"):
            continue
        lines.append(
            f"**KV fill threshold is fragile:** C={record['chains']}, L={record['chain_length']} "
            f"has only {row['excess_ms']:.6f} ms excess over the saved network assumption, "
            f"with {percent(row['drift'])} matched paired-honest drift. "
            "The illustrative perturbation consumes that margin; this is not a corrected measurement.")
        longer = [candidate for candidate in rows
                  if candidate["key"][0] == row["key"][0]
                  and candidate["key"][1] == row["key"][1]
                  and candidate["key"][2] > row["key"][2]]
        if longer:
            comparison = max(longer, key=lambda candidate: candidate["key"][2])
            lines.append(
                f"At the same state/C, larger L={comparison['key'][2]} has a measured gap of "
                f"{comparison['gap_ms']:.6f} ms and {comparison['excess_ms']:.6f} ms excess "
                f"over that assumption ({comparison['status']}).")
    return lines


def render_run(source, output, fraction):
    data = source.read_bytes()
    result = json.loads(data)
    if result.get("group_audit", {}).get("ok") is not True:
        raise ValueError(f"{source}: requires a passing saved full group audit")
    if (result.get("quick") or not result.get("sharded", {}).get("complete")
            or result.get("analysis", {}).get("blocked")):
        raise ValueError(f"{source}: requires a complete, compatible full run")
    link = Path(os.path.relpath(source.resolve(), output.parent.resolve())).as_posix()
    audit = result["group_audit"]
    lines = [
        f"## {result['env']['gpu']}",
        "",
        f"- Source: [{source.name}]({link}); run `{result['run_id']}`.",
        f"- SHA-256: `{hashlib.sha256(data).hexdigest()}`.",
        f"- Saved commit `{result['env']['git_commit']}`; group `{audit['group']}`; "
        f"full group audit **passes**, {len(audit['received_shards'])}/{len(audit['planned_shards'])} shards.",
        f"- Long-chain cutoff from `config.partial_length`: L ≥ {result['config']['partial_length']}; "
        f"saved assumed network uncertainty: {result['analysis']['rtt_ms_assumed']:g} ms (not measured).",
        "",
        "### Largest absolute paired-honest drift diagnostics",
        "",
    ]
    lines += drift_table(result)
    lines += ["", "### Unmasked long-chain sensitivity", ""]
    rows = long_windows(result, fraction)
    lines += window_table(rows)
    lines += [""] + fragile_notes(rows) + [""]
    return lines


def review(sources, output, fraction=0.05):
    lines = [
        "# Drift and deadline sensitivity review",
        "",
        "For the VCF engineer. Read-only review of immutable final saved runs; no new measurements.",
        "",
        "## Interpretation",
        "",
        "- Drift = paired-honest median / designated stride-one honest median − one, "
        "matched by state/C/L/R. Both honest measurements use the same layout, even when the attack "
        "uses another stride. The designated baseline follows `report.honest_records`, not the luckiest duplicate.",
        "- Shards can use different physical GPUs of the same model. Drift mixes inter-device variation "
        "and execution history; it is not an isolated clock effect. Post-point clocks are snapshots after "
        "the attack/paired-honest point, not clocks measured throughout either timing.",
        "- Largest-overall rows include all lengths; host-overhead and long-chain subsets are shown "
        "separately (rows may repeat). L=0 reads no state: its host/launch-overhead outliers are not "
        "evidence of long-chain memory-read drift. Masked long-chain drift is not an unmasked correction.",
        "- Strongest means lowest saved p5 among valid tested memory-freeing full cheats, excluding "
        "calibration and partial cheats retaining a positive raw honest fraction. Honest edge uses the "
        "best designated layout's p99 with at least 100 samples, otherwise p95, as in `report.honest_edge`. "
        "Gap = cheat p5 − honest edge; this is not the median of paired differences.",
        f"- **Illustrative {fraction * 100:g}%-of-honest-edge sensitivity screen (parameter):** "
        "perturbation = parameter × honest edge; illustrative remaining = gap − saved assumed network "
        "uncertainty − perturbation. A positive observed network-adjusted gap that becomes nonpositive "
        "is **threshold fragile**. This parameter is **NOT measured uncertainty or a correction**.",
        "- Never normalize times by drift: CPU/GPU mixtures and different attack/edge layouts make that "
        "invalid. All observed gaps below remain unmodified. The screen is not a drift-derived bound.",
        "- These empirical quantile separations cover only tested attacks and assumed hardware/network "
        "conditions. They do not certify false-accept or false-reject rates or security lower bounds. "
        "An audit pass verifies saved-run coverage/correctness, not those rates.",
        "",
    ]
    for source in sources:
        lines += render_run(source, output, fraction)
    command = [".venv/bin/python", "scripts/review_drift.py"]
    command += [str(source) for source in sources]
    command += ["--sensitivity", str(fraction), "--out", str(output)]
    lines += ["## Reproduce", "", "```sh", shlex.join(command), "```", ""]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sources", nargs="+", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--sensitivity", type=float, default=0.05,
                        help="illustrative fraction of honest edge, not measured uncertainty")
    args = parser.parse_args()
    if not 0 <= args.sensitivity <= 1:
        parser.error("--sensitivity must be between zero and one")
    output = args.out.resolve()
    if output in [source.resolve() for source in args.sources]:
        parser.error("--out cannot overwrite a source")
    if any(parent.name == "results" for parent in output.parents):
        parser.error("--out must be outside results directories")
    markdown = review(args.sources, args.out, args.sensitivity)
    args.out.write_text(markdown)


if __name__ == "__main__":
    main()
