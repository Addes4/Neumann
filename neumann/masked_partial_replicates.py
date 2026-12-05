"""Offload limit across separate GPUs: one row per container, then the spread per case. No GPU work.

    python -m neumann.masked_partial_replicates results/masked-partial-replicates/<group>/*.json \
        --out results/analysis/<name>.json --markdown docs/<name>.md

Each container measures KV and weights on its own GPU with its own honest baseline, so every number is
same-GPU. The spread across containers is the point: one container's crossing is not a general limit.

Per container, state and mask rounds:
- D is the best honest p99 on that GPU. A share passes a deadline D + slack when the cheater's p95 is at or
  below it (the median criterion is reported next to it).
- crossing: linear interpolation of p95 between the last passing share and the first failing share (raw
  points, no smoothing). `passes_above_first_fail` counts shares above the first failure that pass again,
  which flags noise.
- bandwidth regime only: a straight line through the points that are clearly host-bound (median more than
  0.3 ms over the honest median, shares up to 4%) gives the host-path speed in GB/s, and the formula
  knee = honest time x host speed / bytes read per challenge.
"""

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

SLACKS = (0.05, 0.5)
HOST_BOUND_MS = 0.3
FIT_MAX_SHARE = 0.04  # above a few percent the cost per host read grows (superlinear), so fit only the knee region


def gpu_model(result):
    name = (result["env"].get("gpu") or "").replace("NVIDIA ", "")
    return name.split(" ")[0] if name else "unknown"


def crossing(shares, values, deadline):
    first_fail = next((i for i, value in enumerate(values) if value > deadline), None)
    if first_fail is None:
        return dict(status="above_grid", share=None, last_pass=shares[-1], first_fail=None, passes_above=0)
    if first_fail == 0:
        return dict(status="below_grid", share=None, last_pass=None, first_fail=shares[0], passes_above=0)
    lower, upper = first_fail - 1, first_fail
    fraction = (deadline - values[lower]) / (values[upper] - values[lower])
    share = shares[lower] + fraction * (shares[upper] - shares[lower])
    passes_above = sum(value <= deadline for value in values[first_fail + 1:])
    return dict(status="finite", share=float(share), last_pass=shares[lower], first_fail=shares[upper],
                passes_above=int(passes_above))


def container_rows(result, path):
    rows = []
    probes = result.get("host_probes", [])
    h2d = [probe["h2d_GBps"] for probe in probes if "h2d_GBps" in probe]
    d2h = [probe["d2h_GBps"] for probe in probes if "d2h_GBps" in probe]
    host = result["env"].get("host", {})
    groups = defaultdict(list)
    for record in result["records"]:
        groups[(record["state_kind"], record["regime"], record["mask_rounds"])].append(record)
    for (kind, regime, rounds), records in sorted(groups.items()):
        assert len({record["gpu_uuid"] for record in records}) == 1
        honest = [record for record in records if record["method"] == "honest"]
        deadline = min(record["timing_ms"]["p99"] for record in honest)
        honest_median = min(record["timing_ms"]["median"] for record in honest)
        by_share = defaultdict(list)
        for record in records:
            if record["method"] != "honest":
                by_share[record["host_fraction"]].append(record)
        shares = sorted(by_share)
        p95 = [min(record["timing_ms"]["p95"] for record in by_share[share]) for share in shares]
        median = [min(record["timing_ms"]["median"] for record in by_share[share]) for share in shares]
        first = records[0]
        row = dict(source=str(path), run_id=result["run_id"], gpu=result["env"].get("gpu"),
                   gpu_model=gpu_model(result), gpu_uuid=first["gpu_uuid"],
                   cloud=host.get("modal_cloud_provider"), region=host.get("modal_region"),
                   cpu_vendor=host.get("cpu_vendor"), cpu_family=host.get("cpu_family"),
                   cpu_model=host.get("cpu_model"),
                   h2d_GBps=float(np.median(h2d)) if h2d else None,
                   d2h_GBps=float(np.median(d2h)) if d2h else None,
                   state_kind=kind, regime=regime, mask_rounds=rounds, chains=first["chains"],
                   chain_length=first["chain_length"], honest_p99_ms=deadline, honest_median_ms=honest_median,
                   shares=shares, best_p95_ms=p95, best_median_ms=median,
                   control_p95_ms=p95[0] if shares and shares[0] == 0 else None, crossings={})
        for slack in SLACKS:
            row["crossings"][f"{slack:g}"] = dict(p95=crossing(shares, p95, deadline + slack),
                                                  median=crossing(shares, median, deadline + slack))
        if regime == "bandwidth":
            bound = [(share, value) for share, value in zip(shares, median, strict=True)
                     if value > honest_median + HOST_BOUND_MS and share <= FIT_MAX_SHARE]
            if len(bound) >= 2:
                x = np.array([share for share, _ in bound])
                y = np.array([value for _, value in bound])
                slope, intercept = np.polyfit(x, y, 1)
                read_bytes = first["chains"] * first["chain_length"] * first["item_bytes"]
                row.update(host_bound_points=len(bound), slope_ms_per_percent=float(slope / 100),
                           intercept_ms=float(intercept),
                           host_path_GBps=float(read_bytes / (slope / 1e3) / 1e9),
                           hbm_effective_GBps=float(read_bytes / (honest_median / 1e3) / 1e9),
                           formula_knee=float((honest_median - intercept) / slope),
                           formula_knee_ratio=float((read_bytes / (slope / 1e3)) / (read_bytes / (honest_median / 1e3))))
        # Host-side interference: below the knee (median near honest), many slow cheater runs while the honest
        # runs interleaved with them on the same GPU stay fast.
        flagged = []
        for share in shares:
            if share == 0:
                continue
            record = min(by_share[share], key=lambda item: item["timing_ms"]["p95"])
            attack = np.array([sample["response_ms"] for sample in record["samples"]])
            paired = np.array([sample["paired_honest_ms"] for sample in record["samples"]])
            slow = float(np.mean(attack > np.median(attack) + HOST_BOUND_MS))
            paired_slow = float(np.mean(paired > np.median(paired) + HOST_BOUND_MS))
            if slow >= 0.1 and paired_slow <= 0.02 and np.median(attack) <= honest_median + HOST_BOUND_MS:
                flagged.append(dict(share=share, slow_fraction=slow, paired_honest_slow_fraction=paired_slow,
                                    median_ms=float(np.median(attack)), p95_ms=float(np.percentile(attack, 95)),
                                    t_start_utc=record.get("t_start_utc")))
        row["interference"] = flagged
        rows.append(row)
    return rows


def summarize(rows):
    cases = defaultdict(list)
    for row in rows:
        cases[(row["gpu_model"], row["state_kind"], row["regime"], row["mask_rounds"])].append(row)
    summary = []
    for (model, kind, regime, rounds), case_rows in sorted(cases.items()):
        for slack in SLACKS:
            for criterion in ("p95", "median"):
                found = [row["crossings"][f"{slack:g}"][criterion] for row in case_rows]
                finite = [item["share"] for item in found if item["status"] == "finite"]
                summary.append(dict(
                    gpu_model=model, state_kind=kind, regime=regime, mask_rounds=rounds, slack_ms=slack,
                    criterion=criterion, containers=len(case_rows), finite=len(finite),
                    below_grid=sum(item["status"] == "below_grid" for item in found),
                    above_grid=sum(item["status"] == "above_grid" for item in found),
                    noisy=sum(item["passes_above"] > 0 for item in found),
                    min=min(finite) if finite else None, median=float(np.median(finite)) if finite else None,
                    max=max(finite) if finite else None, all=finite))
    return summary


def pct(value, digits=2):
    return "—" if value is None else f"{100 * value:.{digits}f}%"


def render(analysis):
    rows, summary = analysis["containers"], analysis["summary"]
    lines = ["## Offload limit across separate GPUs", "",
             f"Containers: {len({row['source'] for row in rows})} result files from "
             f"{len({row['gpu_uuid'] for row in rows})} GPUs. Each GPU measured KV and weights itself, with its own "
             "honest baseline D (best honest p99). Shares ran in shuffled order. A share passes when the cheater's "
             "p95 is at or below D + slack. The crossing interpolates between the last passing and first failing "
             "raw points. Nothing is pooled across GPUs.", "",
             "### Spread of the crossing (p95 criterion)", "",
             "| GPU | state | regime | R | deadline | containers | min | median | max | noisy |",
             "|---|---|---|---:|---|---:|---:|---:|---:|---:|"]
    for item in summary:
        if item["criterion"] != "p95":
            continue
        extra = ""
        if item["below_grid"] or item["above_grid"]:
            extra = f" ({item['below_grid']} below grid, {item['above_grid']} above grid)"
        lines.append(f"| {item['gpu_model']} | {item['state_kind']} | {item['regime']} | {item['mask_rounds']} "
                     f"| D+{item['slack_ms']:g} ms | {item['finite']}/{item['containers']}{extra} | {pct(item['min'])} "
                     f"| {pct(item['median'])} | {pct(item['max'])} | {item['noisy']} |")
    lines += ["", "“noisy” counts containers where a share above the first failing one passes again.", "",
              "### Host-path speed and the formula (bandwidth regime, R = 1)", "",
              "knee = honest time × host-path speed / bytes read per challenge = host-path speed / effective HBM "
              "speed. Host-path speed comes from the slope of the host-bound points; bulk H2D is a separate "
              "pinned-copy probe in the same container.", "",
              "| GPU | cloud | CPU | state | bulk H2D GB/s | host-path GB/s | effective HBM GB/s | formula knee "
              "| measured crossing D+0.05 (p95) |", "|---|---|---|---|---:|---:|---:|---:|---:|"]
    for row in rows:
        if row["regime"] != "bandwidth" or row["mask_rounds"] != 1:
            continue
        cross = row["crossings"]["0.05"]["p95"]
        cpu = f"{row['cpu_vendor'] or '?'} {row['cpu_family'] or ''}/{row['cpu_model'] or ''}".strip()
        lines.append(f"| {row['gpu_model']} {row['gpu_uuid'][-8:]} | {row['cloud'] or '?'} | {cpu} | {row['state_kind']} "
                     f"| {row['h2d_GBps'] or 0:.1f} | {row.get('host_path_GBps', 0) or 0:.1f} "
                     f"| {row.get('hbm_effective_GBps', 0) or 0:.0f} | {pct(row.get('formula_knee'))} "
                     f"| {pct(cross['share']) if cross['status'] == 'finite' else cross['status']} |")
    lines.append("")
    flagged = [(row, item) for row in rows for item in row["interference"]]
    lines += ["### Host-side interference", "",
              "Points below the knee where at least 10% of cheater runs were more than 0.3 ms slower than their "
              "median while the honest runs interleaved with them on the same GPU stayed fast (at most 2% slow). "
              "These inflate p95 without a slower median.", ""]
    if flagged:
        lines += ["| GPU | state | regime | R | share | slow cheater runs | slow honest runs | median | p95 |",
                  "|---|---|---|---:|---:|---:|---:|---:|---:|"]
        for row, item in flagged:
            lines.append(f"| {row['gpu_model']} {row['gpu_uuid'][-8:]} | {row['state_kind']} | {row['regime']} "
                         f"| {row['mask_rounds']} | {pct(item['share'])} | {100 * item['slow_fraction']:.0f}% "
                         f"| {100 * item['paired_honest_slow_fraction']:.0f}% | {item['median_ms']:.2f} ms "
                         f"| {item['p95_ms']:.2f} ms |")
    else:
        lines.append("None found.")
    lines.append("")
    return lines


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", nargs="+", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--markdown", type=Path)
    arguments = parser.parse_args(argv)
    from scripts.report_masked_partial import audit_result

    rows = []
    for path in arguments.results:
        result = json.loads(path.read_text())
        audit_result(result)
        rows.extend(container_rows(result, path))
    analysis = dict(analysis="masked-partial-replicates", slacks_ms=list(SLACKS), host_bound_ms=HOST_BOUND_MS,
                    source_sha256={str(path): hashlib.sha256(path.read_bytes()).hexdigest()
                                   for path in arguments.results},
                    containers=rows, summary=summarize(rows))
    arguments.out.parent.mkdir(parents=True, exist_ok=True)
    arguments.out.write_text(json.dumps(analysis, indent=1) + "\n")
    print("wrote", arguments.out)
    text = "\n".join(render(analysis))
    if arguments.markdown:
        arguments.markdown.write_text(text + "\n")
        print("wrote", arguments.markdown)
    print(text)


if __name__ == "__main__":
    main()
