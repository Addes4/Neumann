"""Deadline-window analysis and plots. Reads only saved results (never invents numbers).

    python -m neumann.report results/latest.json

Definitions (stated in the JSON too):
  honest edge   = honest p99 (p95 if fewer than 100 runs), best honest layout (stride) at that (state, C, L)
  cheater edge  = cheater p5 (fastest 5% of its runs)
  gap           = cheater edge - honest edge. A window exists for a network uncertainty u if gap > u: the
                  verifier must add the round trip to the deadline, and any error in its estimate is time a
                  cheater can use. We report u = 0, 0.05 ms and the assumed 0.5 ms same-site round trip.
  cheat budget  = largest fraction of GPU memory any valid cheat frees while its p95 stays under the deadline
                  honest edge x (1 + slack) + u.
Measured attack costs are upper bounds on the best possible attack cost, not security lower bounds:
a better cheater may be faster.
"""

import json
import sys
from pathlib import Path

import numpy as np

RTT_MS = 0.5  # assumed verifier<->prover round trip on the same site (not measured)
NET_MS = [0.0, 0.05, RTT_MS]
SLACKS = [0.0, 0.1, 0.25, 0.5, 1.0]
NOT_PROVERS = {"gather_ceiling", "mask_throughput"}
MASK_ATTACKS = {
    "mask_regen_bulk", "mask_regen_perread", "mask_regen_cooperative",
    "mask_cpu_compute", "mask_offload_zerocopy", "mask_regen_gpu_bulk",
}

# Every record carries these keys (null when they do not apply), so downstream readers of results/latest.json
# (the front end, a colleague's game.py) can rely on them.
RECORD_KEYS = ["method", "family", "variant", "state_kind", "model", "gpu", "backend", "item_bytes", "state_bytes",
               "chains", "chain_length", "stride", "honest_fraction", "mask_rounds", "mask_throughput_GBps",
               "mask_vs_hbm", "timing_ms", "y_matches_honest", "gpu_mem_freed_bytes", "gpu_mem_freed_fraction",
               "notes"]
TIMING_KEYS = ["median", "p5", "p95", "p1", "p99", "mean", "min", "max", "n"]


def normalize(r: dict) -> dict:
    for k in RECORD_KEYS:
        r.setdefault(k, None)
    if r["mask_rounds"] is None:
        r["mask_rounds"] = 0
    if isinstance(r["timing_ms"], dict):
        for k in TIMING_KEYS:
            r["timing_ms"].setdefault(k, None)
    return r


def honest_edge(r):
    t = r["timing_ms"]
    return (t["p99"], "p99") if t.get("p99") is not None and t["n"] >= 100 else (t["p95"], "p95")


def _k(r):
    return (r["state_kind"], r["chains"], r["chain_length"], r.get("mask_rounds") or 0)


def is_full_cheat(r):
    """Memory-freeing cheats with no raw honest fraction retained."""
    return ((r.get("gpu_mem_freed_bytes") or 0) > 0
            and r["family"] not in ("honest", "calibration")
            and r["method"] not in NOT_PROVERS
            and not (r["family"] == "partial" and (r.get("honest_fraction") or 0) > 0))


def honest_records(records):
    """Choose one measurement per layout, not the luckiest duplicate across physical GPUs."""
    selected = {}
    for record in records:
        if record["method"] != "honest":
            continue
        key = (*_k(record), record["stride"])
        previous = selected.get(key)

        def priority(candidate):
            runs = candidate["timing_ms"]["n"]
            primary = (candidate.get("shard") or "").endswith("-honest")
            return (runs >= 100, primary, runs)

        if previous is None or priority(record) > priority(previous):
            selected[key] = record
    return list(selected.values())


def _incompatible_challenges(res, records):
    """Absent legacy metadata is unknown, not evidence of a different challenge."""
    reasons = []
    sharded = res.get("sharded") or {}
    if sharded.get("analysis_compatible") is False:
        reasons.append("sharded.analysis_compatible is false: merge marked challenges incompatible")
    groups = {}
    for record in records:
        groups.setdefault(_k(record), []).append(record)
    for key, group in groups.items():
        fields = ["model", "state_bytes", "item_bytes", "source_state_sha256"]
        if key[3]:
            fields.append("mask_seed")
        for field in fields:
            values = {record[field] for record in group if record.get(field) is not None}
            if len(values) > 1:
                reasons.append(f"{key}: incompatible {field}: {sorted(values, key=str)!r}")
    return reasons


def annotate(res: dict) -> dict:
    recs = [normalize(r) for r in res["records"]]
    gpu = res["env"].get("gpu", "?")
    for r in recs:
        r.pop("extra_ms_vs_honest", None)
        r.pop("slowdown_vs_honest", None)
    res["record_keys"] = RECORD_KEYS
    reasons = _incompatible_challenges(res, recs)
    if reasons:
        res["analysis"] = dict(
            status="blocked", analysis_compatible=False, blocked=True,
            reason="; ".join(reasons), reasons=reasons,
            hardware_assumption=f"assumes prover hardware = {gpu}",
            windows=[], cheat_budget=[], mask_window=[], fixed_overhead=[],
            min_chain_length_with_window_at_rtt={})
        return res
    provers = [r for r in recs if r["method"] not in NOT_PROVERS]
    hon, hon_median, hon1 = {}, {}, {}
    for r in honest_records(provers):
        k = _k(r)
        if r["stride"] == 1:
            hon1[k] = r
        if k not in hon or honest_edge(r)[0] < honest_edge(hon[k])[0]:
            hon[k] = r
        if k not in hon_median or r["timing_ms"]["median"] < hon_median[k]["timing_ms"]["median"]:
            hon_median[k] = r
    base_L0 = {(k[0], k[1], k[3]): h for k, h in hon.items() if k[2] == 0}
    for r in provers:
        h = hon_median.get(_k(r))
        if r["method"] == "honest" or not h:
            continue
        paired = r.get("extra_ms_paired")
        # Extra time = cheater median - median of the fastest honest layout at the same point (honest timed back to
        # back). The per-nonce paired difference is kept too, but on a T4 the paired honest run depends on what ran
        # before it (clock and power management after idle or power-heavy cheats), see analysis.honest_drift.
        r["extra_ms_vs_honest"] = dict(
            median=r["timing_ms"]["median"] - h["timing_ms"]["median"],
            source="cheater median - fastest honest median",
            honest_stride=h["stride"], honest_gpu_uuid=h.get("gpu_uuid"),
            honest_median_ms=h["timing_ms"]["median"],
            paired_median=paired["median"] if paired else None,
            p5_vs_honest_edge=r["timing_ms"]["p5"] - honest_edge(hon[_k(r)])[0])
        r["slowdown_vs_honest"] = r["timing_ms"]["median"] / h["timing_ms"]["median"] if h["timing_ms"]["median"] else None

    windows, budgets = [], []
    for k, h in sorted(hon.items(), key=lambda kv: str(kv[0])):
        if k[2] == 0:
            continue  # no memory is read at L = 0
        same = [r for r in provers if _k(r) == k and r["method"] != "honest" and r["y_matches_honest"]]
        full = [r for r in same if is_full_cheat(r)]
        he, stat = honest_edge(h)
        l0 = base_L0.get((k[0], k[1], k[3]))
        w = dict(state_kind=k[0], chains=k[1], chain_length=k[2], mask_rounds=k[3], regime=h.get("regime"),
                  honest_median_ms=h["timing_ms"]["median"], honest_edge_ms=he, honest_edge_stat=stat,
                  honest_stride=h["stride"], honest_runs=h["timing_ms"]["n"],
                  honest_edge_stride=h["stride"], honest_edge_gpu_uuid=h.get("gpu_uuid"),
                 overhead_dominated=bool(l0 and l0["timing_ms"]["median"] > 0.2 * h["timing_ms"]["median"]))
        if full:
            best = min(full, key=lambda r: r["timing_ms"]["p5"])
            gap = best["timing_ms"]["p5"] - he
            w.update(best_full_cheat=best["method"] + (f"/s{best['stride']}" if best["stride"] != 1 else ""),
                     best_full_cheat_freed_fraction=best["gpu_mem_freed_fraction"],
                     best_full_cheat_p5_ms=best["timing_ms"]["p5"], gap_ms=gap,
                     window_exists={str(u): gap > u for u in NET_MS},
                     deadline_ms=dict(lo=he + RTT_MS, hi=best["timing_ms"]["p5"] + RTT_MS),
                     window_ratio=best["timing_ms"]["p5"] / he if he else None,
                     **_drift(best, hon1.get(k)))
        windows.append(w)
        if same:
            rows = []
            for s in SLACKS:
                for u in (0.0, RTT_MS):
                    d = he * (1 + s) + u
                    ok = [r for r in same if (r.get("gpu_mem_freed_bytes") or 0) > 0
                          and r["timing_ms"]["p95"] <= d]
                    b = max(ok, key=lambda r: r["gpu_mem_freed_fraction"], default=None)
                    rows.append(dict(slack=s, net_ms=u, deadline_compute_ms=d,
                                     max_freed_fraction=b["gpu_mem_freed_fraction"] if b else 0.0,
                                     max_freed_bytes=b["gpu_mem_freed_bytes"] if b else 0, by=_label(b) if b else None))
            budgets.append(dict(state_kind=k[0], chains=k[1], chain_length=k[2], mask_rounds=k[3],
                                regime=h.get("regime"), honest_edge_ms=he, rows=rows))
    min_L = {}
    for w in windows:
        if w.get("window_exists", {}).get(str(RTT_MS)) and not w["mask_rounds"]:
            key = f"{w['state_kind']}/C={w['chains']}"
            min_L[key] = min(min_L.get(key, 10**9), w["chain_length"])
    drifts = []
    for r in provers:
        if r["method"] != "honest":
            d = _drift(r, hon1.get(_k(r))).get("honest_drift")
            if d is not None:
                drifts.append(d)
    res["analysis"] = dict(
        status="ok", analysis_compatible=True, blocked=False,
        hardware_assumption=f"assumes prover hardware = {gpu}",
        rtt_ms_assumed=RTT_MS, net_uncertainty_ms=NET_MS,
        fixed_overhead=[dict(state_kind=k[0], chains=k[1], mask_rounds=k[3], honest_median_ms_at_L0=h["timing_ms"]["median"])
                        for k, h in hon.items() if k[2] == 0],
        windows=windows, cheat_budget=budgets, min_chain_length_with_window_at_rtt=min_L,
        mask_window=mask_windows(res, hon),
         honest_drift=dict(
             definition="median of a cheater's paired honest runs (same GPU and nonces as the cheater) / median of the "
                        "designated stride-1 honest record, minus 1 (not necessarily the edge-selected layout). "
                        "Sharded runs: different GPUs of the same model.",
            n=len(drifts), median=float(np.median(drifts)) if drifts else None,
            max_abs=float(np.max(np.abs(drifts))) if drifts else None),
        notes=__doc__.split("Definitions")[1].strip())
    return res


def _drift(r, h):
    """Paired honest speed vs the designated stride-1 honest record, not necessarily the edge baseline.
    In a sharded run they are different physical GPUs of the same model; in a single-GPU run this is time drift."""
    p = r.get("honest_paired_ms")
    if not p or not h or not h["timing_ms"]["median"]:
        return {}
    return dict(cheat_gpu_honest_median_ms=p["median"], honest_drift=p["median"] / h["timing_ms"]["median"] - 1,
                 cheat_gpu_uuid=r.get("gpu_uuid"), honest_gpu_uuid=h.get("gpu_uuid"),
                 honest_drift_stride=h["stride"], honest_drift_gpu_uuid=h.get("gpu_uuid"))


def _label(r):
    s = r["method"]
    if r.get("honest_fraction") not in (None, 0.0):
        s += f"@{r['honest_fraction']}"
    if r.get("host_fraction") is not None:
        s += f"@host{r['host_fraction']}"
    if r.get("cpu_share") is not None:
        s += f"@cpu{r['cpu_share']}"
    return s + f"/s{r['stride']}"


def mask_windows(res, hon):
    """Screen every tested memory-freeing masked attack, both individually and together."""
    gpu = res["env"].get("gpu", "?")
    out = []
    thr = {(r["state_kind"], r["mask_rounds"]): r for r in res["records"] if r["method"] == "mask_throughput"}
    kinds = sorted({k[0] for k in thr})
    for kind in kinds:
        attacks = [r for r in res["records"] if r["state_kind"] == kind and r.get("mask_rounds")
                   and r["method"] not in NOT_PROVERS and r["method"] != "honest"
                   and r["family"] != "calibration" and (r.get("gpu_mem_freed_bytes") or 0) > 0]
        methods = sorted({r["method"] for r in attacks})
        expected = MASK_ATTACKS | set(methods)
        for cheat in methods + ["strongest_tested_attack"]:
            aggregate = cheat == "strongest_tested_attack"
            rows, good = [], []
            for (kk, R), t in sorted(thr.items()):
                if kk != kind:
                    continue
                keeps_up = t["mask_vs_hbm"] is not None and t["mask_vs_hbm"] >= 1.0
                cands = [r for r in attacks if (aggregate or r["method"] == cheat)
                         and r["mask_rounds"] == R and r["y_matches_honest"]]
                comparisons = []
                for c in cands:
                    h = hon.get(_k(c))
                    if h:
                        comparisons.append((c["timing_ms"]["p5"] - honest_edge(h)[0], c))
                slow_enough = None
                if comparisons and len(comparisons) == len(cands):
                    slow_enough = all(gap > 0 for gap, _ in comparisons)
                measured = sorted({c["method"] for _, c in comparisons})
                row = dict(R=R, mask_vs_hbm=t["mask_vs_hbm"], keeps_up=keeps_up,
                           cheat_misses_deadline=slow_enough, measured_methods=measured)
                if comparisons:
                    gap, strongest = min(comparisons, key=lambda comparison: comparison[0])
                    row.update(strongest_attack=_label(strongest), min_gap_ms=gap)
                if aggregate:
                    row["missing_methods"] = sorted(expected - set(measured))
                    row["limited_attack_coverage"] = bool(row["missing_methods"])
                rows.append(row)
                if keeps_up and slow_enough:
                    good.append(R)
            if not rows:
                continue
            if good:
                tested = [row["R"] for row in rows]
                line = f"Mask window on {gpu} ({kind}, vs {cheat}): window at R = {good} of tested R = {tested}"
            else:
                why = []
                if not any(r["keeps_up"] for r in rows):
                    why.append("no R keeps up with memory bandwidth")
                if not any(r["cheat_misses_deadline"] for r in rows):
                    why.append(f"no R establishes that {cheat} misses the deadline")
                if not why:
                    why.append("the R values that keep up are exactly those the cheat can beat")
                line = f"Mask window on {gpu} ({kind}, vs {cheat}): empty ({'; '.join(why)})"
            detail = dict(state_kind=kind, cheat=cheat, rows=rows, line=line)
            if aggregate:
                missing = sorted({method for row in rows for method in row["missing_methods"]})
                measured = sorted({method for row in rows for method in row["measured_methods"]})
                detail.update(measured_methods=measured, missing_methods=missing,
                              limited_attack_coverage=bool(missing),
                              definition="A tested-attack defense window requires every valid memory-freeing masked "
                                         "attack's p5 to exceed its matched honest edge, and mask throughput >= HBM.")
                detail["line"] += "; every tested valid memory-freeing attack must miss its matched deadline"
                if missing:
                    detail["line"] += f"; limited attack coverage (missing at one or more R: {', '.join(missing)})"
            out.append(detail)
    return out


# ---------------------------------------------------------------- plots

STYLE = {
    "honest": ("#222222", "o"),
    "offload_zerocopy": ("#1f77b4", "s"),
    "offload_naive": ("#aec7e8", "v"),
    "offload_swapin": ("#17becf", "^"),
    "compress_perread": ("#d62728", "D"),
    "compress_cooperative": ("#e377c2", "d"),
    "compress_split": ("#ff7f0e", "p"),
    "compress_bulk": ("#ff9896", "P"),
    "cpu_compute": ("#9467bd", "X"),
    "hybrid_offload_zerocopy": ("#2ca02c", "<"),
    "hybrid_compress_perread": ("#bcbd22", ">"),
    "hybrid_compress_cooperative": ("#7f7f00", "h"),
    "recompute": ("#8c564b", "*"),
    "gather_ceiling": ("#7f7f7f", "."),
}


def plots(res: dict, out_dir) -> list[Path]:
    if res.get("analysis", {}).get("blocked"):
        return []
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_dir = Path(out_dir)
    valid = [r for r in res["records"] if r.get("y_matches_honest") is not False]
    recs = [r for r in valid if r["method"] != "honest"] + honest_records(valid)
    gpu = res["env"].get("gpu", "?")
    ib = res["config"].get("item_bytes", 16)
    files = []
    sweep = [r for r in recs if not r.get("mask_rounds") and r.get("chains")]
    kinds = sorted({r["state_kind"] for r in sweep})
    chains = sorted({r["chains"] for r in sweep})
    if not kinds:
        return files
    win = res.get("analysis", {}).get("windows", [])

    # 1) response time vs chain length, per method, window shaded
    fig, axes = plt.subplots(len(kinds), len(chains), figsize=(6.8 * len(chains), 5.0 * len(kinds)), squeeze=False)
    for i, kind in enumerate(kinds):
        for j, C in enumerate(chains):
            ax = axes[i][j]
            sel = [r for r in sweep if r["state_kind"] == kind and r["chains"] == C
                   and r["method"] in STYLE and r["chain_length"] > 0]
            for m, (color, marker) in STYLE.items():
                best = {}  # fastest layout (stride) per chain length
                for r in sel:
                    if r["method"] == m and (r["chain_length"] not in best
                                             or r["timing_ms"]["median"] < best[r["chain_length"]]["timing_ms"]["median"]):
                        best[r["chain_length"]] = r
                pts = [best[k] for k in sorted(best)]
                if not pts:
                    continue
                Ls = [r["chain_length"] for r in pts]
                ls = ":" if m == "gather_ceiling" else "-"
                ax.plot(Ls, [r["timing_ms"]["median"] for r in pts], ls, marker=marker, color=color, label=m, lw=1.6, ms=5)
                ax.fill_between(Ls, [r["timing_ms"]["p5"] for r in pts], [r["timing_ms"]["p95"] for r in pts],
                                color=color, alpha=0.08, lw=0)
            ww = sorted((w for w in win if w["state_kind"] == kind and w["chains"] == C and not w["mask_rounds"]
                         and "best_full_cheat_p5_ms" in w), key=lambda w: w["chain_length"])
            if ww:
                positive = [w.get("window_exists", {}).get("0.0", False) for w in ww]
                ax.fill_between([w["chain_length"] for w in ww], [w["honest_edge_ms"] for w in ww],
                                [w["best_full_cheat_p5_ms"] for w in ww], where=positive,
                                facecolor="none", edgecolor="#542788", hatch="////", linewidth=0.7,
                                label="deadline window (hatched): honest edge .. cheat p5")
                measured_windows = [w for w, exists in zip(ww, positive) if exists]
                ax.vlines([w["chain_length"] for w in measured_windows],
                          [w["honest_edge_ms"] for w in measured_windows],
                          [w["best_full_cheat_p5_ms"] for w in measured_windows],
                          color="#542788", linewidth=2, zorder=4)
            reg = next((r.get("regime") for r in sel if r.get("regime")), None)
            ax.set_xscale("log", base=2)
            ax.set_yscale("log")
            ax.set_xlabel("chain length L (dependent reads per chain)")
            ax.set_ylabel("response time, ms (median; band = p5..p95; best layout)")
            ax.set_title(f"{gpu}: {kind} state, {C} chains" + (f" ({reg} regime)" if reg else ""), fontsize=10)
            ax.grid(True, which="both", alpha=0.25)
            ax.legend(fontsize=7, loc="upper left")
    fig.suptitle(f"Memory challenge response time on {gpu}, {ib}-byte lines ({res['run_id']})", fontsize=10)
    fig.tight_layout()
    p = out_dir / f"{res['run_id']}_time_vs_length.png"
    fig.savefig(p, dpi=140)
    plt.close(fig)
    files.append(p)

    # 2) GPU memory freed vs extra response time (the cheater's trade-off)
    L = res["config"].get("partial_length")
    figure_width = max(11.5, 6.8 * len(chains))
    fig, axes = plt.subplots(len(kinds), len(chains),
                             figsize=(figure_width, 4.6 * len(kinds) + 2.0), squeeze=False)
    fams = (("partial_offload", "#1f77b4"), ("partial_compress", "#d62728"), ("partial_comp_offload", "#9467bd"))
    for i, kind in enumerate(kinds):
        for j, C in enumerate(chains):
            ax = axes[i][j]
            for fam, color in fams:
                for s, ls in ((1, "-"), (4, "-."), (32, "--")):
                    pts = sorted((r for r in sweep if r["state_kind"] == kind and r["chains"] == C and r["method"] == fam
                                  and r["chain_length"] == L and r["stride"] == s
                                  and "extra_ms_vs_honest" in r), key=lambda r: r["gpu_mem_freed_fraction"])
                    if not pts:
                        continue
                    ax.plot([r["extra_ms_vs_honest"]["median"] for r in pts],
                             [100 * r["gpu_mem_freed_fraction"] for r in pts], ls, marker="o", color=color,
                             ms=4, label=f"{fam} /s{s}")
            best = {}
            for r in sweep:
                if (r["state_kind"] == kind and r["chains"] == C and r["chain_length"] == L
                        and r["method"] in STYLE and r["method"] != "honest" and "extra_ms_vs_honest" in r):
                    method = r["method"]
                    if method not in best or r["timing_ms"]["median"] < best[method]["timing_ms"]["median"]:
                        best[method] = r
            for r in best.values():
                color, marker = STYLE[r["method"]]
                ax.scatter(r["extra_ms_vs_honest"]["median"], 100 * r["gpu_mem_freed_fraction"],
                           color=color, marker=marker, s=40, zorder=3,
                           label=f"{r['method']} /s{r['stride']}")
            ax.set_xscale("symlog", linthresh=1e-3)
            ax.axvline(0, color="#222222", ls=":", lw=1, label="zero extra time")
            ax.set_xlabel("extra time, ms (cheater median − fastest honest median)\nnegative = faster; signed symlog")
            ax.set_ylabel("GPU memory freed, % of state")
            reg = next((r.get("regime") for r in sweep if r["state_kind"] == kind
                        and r["chains"] == C and r.get("regime")), None)
            ax.set_title(f"{kind} state, C = {C}" + (f" ({reg} regime)" if reg else ""), fontsize=10)
            ax.grid(True, which="both", alpha=0.25)
    legend_entries = {}
    for ax in axes.flat:
        handles, labels = ax.get_legend_handles_labels()
        for handle, label in zip(handles, labels):
            legend_entries.setdefault(label, handle)
    legend = fig.legend(list(legend_entries.values()), list(legend_entries), loc="lower center",
                        bbox_to_anchor=(0.5, 0.015), ncol=3, fontsize=8,
                        title="Curves: partial families; points: fastest median layout per method\n"
                              "s1: chain/thread · s4: 4-lane cooperative · s32: chain/warp",
                        title_fontsize=9)
    fig.suptitle(f"GPU memory freed vs extra time on {gpu}, L = {L}\n{res['run_id']}", fontsize=11)
    # Reserve the legend's measured height, rather than guessing a margin that clips on full sweeps.
    fig.canvas.draw()
    legend_height = legend.get_window_extent(fig.canvas.get_renderer()).height / fig.dpi
    fig.set_size_inches(figure_width, 4.6 * len(kinds) + legend_height + 0.7)
    fig.canvas.draw()
    legend_top = legend.get_window_extent(fig.canvas.get_renderer()).y1 / fig.bbox.height
    fig.tight_layout(rect=(0, legend_top + 0.025, 1, 0.95))
    p = out_dir / f"{res['run_id']}_freed_vs_time.png"
    fig.savefig(p, dpi=140)
    plt.close(fig)
    files.append(p)

    # 3) masking: mask throughput vs R, and response time vs R
    thr = [r for r in res["records"] if r["method"] == "mask_throughput"]
    masked = [r for r in recs if r.get("mask_rounds") and r["method"] != "mask_throughput"]
    if thr or masked:
        mk = sorted({r["state_kind"] for r in thr + masked})
        fig, axes = plt.subplots(len(mk), 2, figsize=(13, 4.6 * len(mk)), squeeze=False)
        for i, kind in enumerate(mk):
            ax = axes[i][0]
            t = sorted((r for r in thr if r["state_kind"] == kind), key=lambda r: r["mask_rounds"])
            if t:
                ax.plot([r["mask_rounds"] for r in t], [r["mask_throughput_GBps"] for r in t], "o-", label="mask generation")
                ax.plot([r["mask_rounds"] for r in t], [r["stream_unmask_GBps"] for r in t], "s--", label="read + unmask (stream)")
                bw = t[0].get("theoretical_mem_bw_GBps")
                if bw:
                    ax.axhline(bw, color="k", ls=":", label=f"theoretical memory BW {bw:.0f} GB/s")
            ax.set_xscale("log", base=2)
            ax.set_yscale("log")
            ax.set_xlabel("mask rounds R")
            ax.set_ylabel("GB/s")
            ax.set_title(f"{gpu}: {kind} state, mask throughput", fontsize=10)
            ax.grid(True, which="both", alpha=0.25)
            ax.legend(fontsize=7)
            ax = axes[i][1]
            C0 = max((r["chains"] for r in masked if r["state_kind"] == kind), default=None)
            methods = ["honest"] + sorted({r["method"] for r in masked
                                           if r["state_kind"] == kind and r["method"] != "honest"})
            for m in methods:
                best = {}
                for record in masked:
                    if record["state_kind"] != kind or record["method"] != m or record["chains"] != C0:
                        continue
                    rounds = record["mask_rounds"]
                    if rounds not in best or record["timing_ms"]["median"] < best[rounds]["timing_ms"]["median"]:
                        best[rounds] = record
                pts = [best[rounds] for rounds in sorted(best)]
                if pts:
                    color = "#222222" if m == "honest" else None
                    ax.errorbar([r["mask_rounds"] for r in pts], [r["timing_ms"]["median"] for r in pts],
                                yerr=[[r["timing_ms"]["median"] - r["timing_ms"]["p5"] for r in pts],
                                      [r["timing_ms"]["p95"] - r["timing_ms"]["median"] for r in pts]],
                                marker="o", color=color, label=m, capsize=3)
            ax.set_xscale("log", base=2)
            ax.set_yscale("log")
            ax.set_xlabel("mask rounds R")
            ax.set_ylabel("response time, ms (median, p5..p95)")
            ax.set_title(f"{gpu}: {kind} state, masked challenge, C={C0}, L={L}", fontsize=10)
            ax.grid(True, which="both", alpha=0.25)
            ax.legend(fontsize=7)
        fig.suptitle(f"Masked state on {gpu} ({res['run_id']})", fontsize=10)
        fig.tight_layout()
        p = out_dir / f"{res['run_id']}_mask.png"
        fig.savefig(p, dpi=140)
        plt.close(fig)
        files.append(p)
    return files


def summary(res: dict) -> str:
    a = res.get("analysis", {})
    lines = [a.get("hardware_assumption", "")]
    if a.get("blocked"):
        return "\n".join(lines + [f"Analysis blocked: {a['reason']}"])
    for w in a.get("windows", []):
        if "gap_ms" not in w:
            continue
        lines.append(f"{w['state_kind']:7s} R={w['mask_rounds']:<2d} C={w['chains']:<6d} L={w['chain_length']:<5d} "
                     f"{w['regime'] or '':9s} honest {w['honest_edge_stat']} {w['honest_edge_ms']:9.3f} ms | fastest cheat "
                     f"{w['best_full_cheat']:28s} p5 {w['best_full_cheat_p5_ms']:9.3f} ms | gap {w['gap_ms']:+9.3f} ms"
                     + (" (overhead-dominated)" if w["overhead_dominated"] else ""))
    for m in a.get("mask_window", []):
        lines.append(m["line"])
    return "\n".join(lines)


def _f(v, d=3):
    return "–" if v is None else f"{v:.{d}f}"


def markdown(res: dict) -> str:
    """Tables for the README, generated from one results file (every number traceable to res['run_id'])."""
    a, env = res.get("analysis", {}), res["env"]
    gpu = env.get("gpu", "?")
    out = [f"_Run `{res['run_id']}` on **{gpu}** (CUDA driver/runtime API versions {env.get('cuda_driver')}/{env.get('cuda_runtime')}, "
           f"commit `{(env.get('git_commit') or '?')[:12]}`, {env.get('item_bytes')}-byte lines). "
            f"{a.get('hardware_assumption', '')}._", ""]
    if a.get("blocked"):
        out.append(f"**Analysis blocked:** {a['reason']}. Raw records are preserved.")
        return "\n".join(out)
    if res.get("quick"):
        out.append("**Quick validation only—not headline performance.**")
    group_audit = res.get("group_audit")
    if group_audit is not None and not group_audit["ok"]:
        out.append("**Incomplete or legacy sweep:** coverage is not certified; these are subset comparisons.")
    recs = res["records"]
    for st in res["states"]:
        out.append(f"- **{st['kind']}** state: {st['model']}, {st['bytes'] / 2**30:.2f} GiB, dtype {st.get('dtype')}"
                   + (f", {st['tokens']} tokens of {st['text_source']}" if st.get("tokens") else ""))
    out += ["", f"**Compression ratios on {gpu} run** (raw = original bytes / compressed bytes; masked = after the mask)", "",
            "| state | mask R | codec | ratio | GPU memory freed | random access on GPU |", "|---|---|---|---|---|---|"]
    for c in res["compression"]:
        if "ratio" in c:
            out.append(f"| {c['state_kind']} | {c.get('mask_rounds', 0)} | {c['codec']}{' (sample)' if c.get('on_sample') else ''} | "
                       f"{c['ratio']:.3f} | {100 * c['freed_fraction']:.1f}% | {'yes' if c.get('random_access_on_gpu') else 'no'} |")
    fo = {(f["state_kind"], f["chains"]): f["honest_median_ms_at_L0"] for f in a.get("fixed_overhead", []) if not f["mask_rounds"]}
    out += ["", f"**Deadline window on {gpu}** (honest edge = p99 when n ≥ 100, otherwise p95; cheater edge = p5; gap = cheater edge − honest edge)", "",
            "| state | chains | regime | L | honest median | honest edge (stat, n) | fastest full cheat | its p5 | gap | window at 0.5 ms RTT uncertainty |",
            "|---|---|---|---|---|---|---|---|---|---|"]
    for w in a.get("windows", []):
        if w["mask_rounds"] or "gap_ms" not in w:
            continue
        out.append(f"| {w['state_kind']} | {w['chains']} | {w['regime'] or ''} | {w['chain_length']} | {_f(w['honest_median_ms'])} | "
                    f"{_f(w['honest_edge_ms'])} ({w['honest_edge_stat']}, {w['honest_runs']}) | {w['best_full_cheat']} ({100 * w['best_full_cheat_freed_fraction']:.0f}% freed) | "
                   f"{_f(w['best_full_cheat_p5_ms'])} | {_f(w['gap_ms'])} | {'yes' if w['window_exists'][str(RTT_MS)] else 'no'}"
                   f"{' (overhead-dominated)' if w['overhead_dominated'] else ''} |")
    dr = a.get("honest_drift") or {}
    if dr.get("n"):
        out += ["", f"Honest speed on the cheaters' own GPU runs vs the designated stride-1 honest record "
                     f"(not necessarily the edge-selected layout): median "
                    f"{dr['median']:+.1%}, worst {dr['max_abs']:.1%} over {dr['n']} cheat points"
                    + (" (sharded run: different physical GPUs of the same model)." if res.get("sharded") else ".")]
    out += ["", "Fixed per-challenge overhead (honest, L = 0): " + ", ".join(
        f"{k[0]} C={k[1]}: {v * 1000:.1f} µs" for k, v in sorted(fo.items()))]
    L = res["config"].get("partial_length")
    out += ["", f"**Every cheat at L = {L} on {gpu}** (extra = cheater median − fastest honest median; paired = median of "
            "per-nonce differences vs an honest run on the same nonce, which on a T4 depends on what ran before it)", "",
            "| state | chains | method | stride | memory freed | median ms | p5 ms | extra ms | paired extra ms | slowdown | y matches |",
            "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in sorted((r for r in recs if r.get("chain_length") == L and not r.get("mask_rounds")
                     and r["method"] not in NOT_PROVERS), key=lambda r: (r["state_kind"], r["chains"], r["gpu_mem_freed_fraction"])):
        ex = r.get("extra_ms_vs_honest", {}).get("median")
        pex = r.get("extra_ms_vs_honest", {}).get("paired_median")
        out.append(f"| {r['state_kind']} | {r['chains']} | {_label(r)} | {r['stride']} | {100 * r['gpu_mem_freed_fraction']:.1f}% | "
                   f"{_f(r['timing_ms']['median'])} | {_f(r['timing_ms']['p5'])} | {_f(ex)} | {_f(pex)} | "
                   f"{_f(r.get('slowdown_vs_honest'), 2)}x | {r['y_matches_honest']} |")
    out += ["", f"**Cheat budget on {gpu}**: most GPU memory any valid cheat frees while its p95 ≤ deadline "
            "(deadline = honest edge × (1 + slack) + network uncertainty; edge = p99 when n ≥ 100, otherwise p95)", "",
            "| state | chains | L | slack | net ms | max memory freed | by |", "|---|---|---|---|---|---|---|"]
    for b in a.get("cheat_budget", []):
        if b["mask_rounds"] or b["chain_length"] != L:
            continue
        for row in b["rows"]:
            if row["slack"] in (0.0, 0.25, 1.0):
                out.append(f"| {b['state_kind']} | {b['chains']} | {b['chain_length']} | {row['slack']} | {row['net_ms']} | "
                           f"{100 * row['max_freed_fraction']:.1f}% | {row['by']} |")
    thr = [r for r in recs if r["method"] == "mask_throughput"]
    if thr:
        methods = sorted({r["method"] for r in recs if r.get("mask_rounds")
                          and r["method"] not in NOT_PROVERS and r["method"] != "honest"})
        columns = " | ".join(f"{method} p5 ms" for method in methods)
        out += ["", f"**Masked state on {gpu}** (L = {L})", "",
                f"| state | R | mask GB/s | % of theoretical memory BW | honest edge ms | {columns} |",
                "|" + "---|" * (5 + len(methods))]
        for t in sorted(thr, key=lambda r: (r["state_kind"], r["mask_rounds"])):
            def p(method, stat):
                rr = [r for r in recs if r["method"] == method and r["state_kind"] == t["state_kind"]
                       and r.get("mask_rounds") == t["mask_rounds"] and r["y_matches_honest"]]
                if not rr:
                    return "–"
                C0 = max(r["chains"] for r in rr)
                candidates = [r for r in rr if r["chains"] == C0]
                if method == "honest":
                    return _f(min(honest_edge(r)[0] for r in honest_records(candidates)))
                r = min(candidates, key=lambda r: r["timing_ms"][stat])
                return _f(r["timing_ms"][stat])
            values = " | ".join(p(method, "p5") for method in methods)
            out.append(f"| {t['state_kind']} | {t['mask_rounds']} | {t['mask_throughput_GBps']:.1f} | "
                       f"{100 * t['mask_vs_hbm']:.0f}% | {p('honest', 'p99')} | {values} |")
        out += [""] + [f"- `{m['line']}`" for m in a.get("mask_window", [])]
    g = [r for r in recs if r["method"] == "gather_ceiling"]
    if g:
        out += ["", f"**Honest kernel vs the random-read ceiling on {gpu}** (ceiling = same reads with independent addresses)", "",
                "| state | chains | L | honest reads/s | ceiling reads/s | honest / ceiling |", "|---|---|---|---|---|---|"]
        hon = {}  # fastest honest layout per point
        for r in honest_records(recs):
            if r["method"] == "honest" and not r.get("mask_rounds"):
                k = (r["state_kind"], r["chains"], r["chain_length"])
                if k not in hon or r["timing_ms"]["median"] < hon[k]["timing_ms"]["median"]:
                    hon[k] = r
        for r in g:
            h = hon.get((r["state_kind"], r["chains"], r["chain_length"]))
            if h:
                hr = r["chains"] * r["chain_length"] / (h["timing_ms"]["median"] / 1e3)
                out.append(f"| {r['state_kind']} | {r['chains']} | {r['chain_length']} | {hr:.3g} | {r['reads_per_s']:.3g} | "
                           f"{hr / r['reads_per_s']:.2f} |")
    if res.get("errors"):
        out += ["", "**Errors during this run** (these parts produced no numbers):", ""] + [
            f"- {e['what']}: `{e['error'][:200]}`" for e in res["errors"]]
    sk = [s_ for s_ in res.get("skipped", []) if "CPU mode" not in s_["reason"]]
    if sk:
        out += ["", "**Skipped** (with reason):", ""] + sorted({f"- {s_.get('state_kind', '')} {s_.get('method')}: {s_['reason']}" for s_ in sk})
    return "\n".join(out)


def headline(res: dict) -> str:
    """A few bullets for the top of the README, generated from one results file."""
    a, gpu = res.get("analysis", {}), res["env"].get("gpu", "?")
    out = [f"**Measured on {gpu}** (run `{res['run_id']}`; {a.get('hardware_assumption', '')}). "
            f"Response time is compute time; the verifier adds the network round trip.", ""]
    if a.get("blocked"):
        out.append(f"**Analysis blocked:** {a['reason']}. Raw records are preserved.")
        return "\n".join(out)
    if res.get("quick"):
        out.append("**Quick validation only—not headline performance.**")
    group_audit = res.get("group_audit")
    if group_audit is not None and not group_audit["ok"]:
        out.append("**Incomplete or legacy sweep:** coverage is not certified; these are subset comparisons.")
    ws = [w for w in a.get("windows", []) if "gap_ms" in w and not w["mask_rounds"]]
    for kind in sorted({w["state_kind"] for w in ws}):
        for C in sorted({w["chains"] for w in ws if w["state_kind"] == kind}, reverse=True):
            sel = sorted((w for w in ws if w["state_kind"] == kind and w["chains"] == C), key=lambda w: w["chain_length"])
            w = sel[-1]
            minL = a.get("min_chain_length_with_window_at_rtt", {}).get(f"{kind}/C={C}")
            reg = f"{w['regime']} regime, " if w["regime"] else ""
            out.append(f"- **{kind}, {reg}C = {C}, L = {w['chain_length']}**: honest {w['honest_edge_stat']} "
                       f"{w['honest_edge_ms']:.3f} ms; fastest full cheat ({w['best_full_cheat']}, frees "
                       f"{w['best_full_cheat_freed_fraction']:.0%} of the state's GPU memory) p5 "
                       f"{w['best_full_cheat_p5_ms']:.3f} ms, {w['window_ratio']:.1f}x honest. "
                        + (f"Shortest measured chain with a window at {RTT_MS} ms network uncertainty: L = {minL}." if minL else
                          f"No chain length we measured has a window at {RTT_MS} ms network uncertainty."))
    mask_summaries = a.get("mask_window", [])
    aggregate_states = {m["state_kind"] for m in mask_summaries if m.get("cheat") == "strongest_tested_attack"}
    for m in mask_summaries:
        if m["state_kind"] in aggregate_states and m.get("cheat") != "strongest_tested_attack":
            continue
        out.append(f"- {m['line']}")
    out += ["", "These are measured attack costs, not security lower bounds. A better cheater may be faster; "
            "the observed separating windows apply only to the attacks tested."]
    return "\n".join(out)


def fill_readme(res: dict, readme: Path):
    """Replace the generated blocks between <!-- RESULTS:X --> and <!-- /RESULTS:X --> markers."""
    import re
    if res.get("experimental"):
        raise ValueError("experimental results cannot populate headline README results")
    if res.get("quick"):
        raise ValueError("quick validation results cannot populate headline README results")
    if res.get("analysis", {}).get("blocked"):
        raise ValueError("incompatible results cannot populate the README")
    if res.get("sharded") and not res["sharded"].get("complete"):
        raise ValueError("incomplete or legacy sweep cannot populate the README")
    s = readme.read_text()
    plot_body = (
        f"Source: [`results/{res['run_id']}.json`](results/{res['run_id']}.json).\n\n"
        f"![Response time versus challenge length](results/{res['run_id']}_time_vs_length.png)\n\n"
        f"![Memory freed versus extra response time](results/{res['run_id']}_freed_vs_time.png)"
    )
    blocks = [("HEADLINE", headline(res)), ("TABLES", markdown(res))]
    if "<!-- RESULTS:PLOTS -->" in s:
        blocks.append(("PLOTS", plot_body))
    for tag, body in blocks:
        s, n = re.subn(rf"<!-- RESULTS:{tag} -->.*?<!-- /RESULTS:{tag} -->|<!-- RESULTS:{tag} -->",
                       lambda _: f"<!-- RESULTS:{tag} -->\n{body}\n<!-- /RESULTS:{tag} -->", s, count=1, flags=re.S)
        assert n == 1, f"marker RESULTS:{tag} not found in {readme}"
    readme.write_text(s)


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    path = Path(args[0] if args else "results/latest.json")
    res = annotate(json.loads(path.read_text()))
    path.write_text(json.dumps(res, indent=1))
    if "--readme" in sys.argv:
        fill_readme(res, Path(args[1] if len(args) > 1 else "README.md"))
        print(headline(res))
    elif "--markdown" in sys.argv:
        print(markdown(res))
    else:
        for f in plots(res, path.parent):
            print(f)
        print(summary(res))
