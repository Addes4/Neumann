"""Deadline-window analysis and the two plots. Reads only saved results (never invents numbers).

    python -m neumann.report results/latest.json
"""

import json
import sys
from pathlib import Path

RTT_MS = 0.5  # assumed verifier<->prover round trip on the same site (not measured)
FULL_CHEATS = {"offload_zerocopy", "offload_naive", "offload_swapin", "compress_perread", "compress_bulk",
               "cpu_compute", "recompute"}
SLACKS = [0.0, 0.1, 0.25, 0.5, 1.0]


def _key(r, stride=None):
    return (r["state_kind"], r["chains"], r["chain_length"], r["stride"] if stride is None else stride)


def annotate(res: dict) -> dict:
    """Add extra_ms_vs_honest to records and a deadline-window analysis to res['analysis']."""
    recs = res["records"]
    hon = {_key(r): r for r in recs if r["method"] == "honest"}
    for r in recs:
        h = hon.get(_key(r)) or hon.get(_key(r, 1))
        if h and r["method"] != "honest":
            r["extra_ms_vs_honest"] = dict(median=r["timing_ms"]["median"] - h["timing_ms"]["median"],
                                           p5_vs_honest_p95=r["timing_ms"]["p5"] - h["timing_ms"]["p95"])
            r["slowdown_vs_honest"] = r["timing_ms"]["median"] / h["timing_ms"]["median"]
    windows, budgets = [], []
    for k, h in sorted(hon.items(), key=lambda kv: str(kv[0])):
        if k[3] != 1:
            continue
        same = [r for r in recs if _key(r)[:3] == k[:3] and r["method"] != "honest" and r["y_matches_honest"]]
        full = [r for r in same if r["method"] in FULL_CHEATS]
        hp95 = h["timing_ms"]["p95"]
        w = dict(state_kind=k[0], chains=k[1], chain_length=k[2], honest_median_ms=h["timing_ms"]["median"],
                 honest_p95_ms=hp95, rtt_ms=RTT_MS)
        if full:
            best = min(full, key=lambda r: r["timing_ms"]["p5"])
            cp5 = best["timing_ms"]["p5"]
            w.update(best_full_cheat=best["method"], best_full_cheat_p5_ms=cp5, window_exists=cp5 > hp95,
                     deadline_min_ms=hp95 + RTT_MS, deadline_max_ms=cp5 + RTT_MS,
                     window_ratio=cp5 / hp95 if hp95 > 0 else None)
        windows.append(w)
        if same:
            rows = []
            for s in SLACKS:
                d = hp95 * (1 + s)
                ok = [r for r in same if r["timing_ms"]["p95"] <= d]
                best = max(ok, key=lambda r: r["gpu_mem_freed_fraction"], default=None)
                rows.append(dict(deadline_slack=s, deadline_compute_ms=d,
                                 max_freed_fraction=best["gpu_mem_freed_fraction"] if best else 0.0,
                                 max_freed_bytes=best["gpu_mem_freed_bytes"] if best else 0,
                                 by=(best["method"] + (f"@{best['honest_fraction']}" if best["honest_fraction"]
                                                       is not None else "") + f"/s{best['stride']}") if best else None))
            budgets.append(dict(state_kind=k[0], chains=k[1], chain_length=k[2], honest_p95_ms=hp95, rows=rows))
    fixed = [dict(state_kind=k[0], chains=k[1], honest_median_ms_at_L0=h["timing_ms"]["median"])
             for k, h in hon.items() if k[2] == 0 and k[3] == 1]
    res["analysis"] = dict(rtt_ms_assumed=RTT_MS, fixed_overhead=fixed, windows=windows, cheat_budget=budgets,
                           notes="Window: deadline D (compute time) must satisfy honest p95 <= D < best full cheat p5. "
                                 "cheat_budget: largest GPU-memory fraction any valid cheat frees while its p95 stays "
                                 "under honest p95 x (1 + slack). The verifier adds the round trip to D.")
    return res


# ---------------------------------------------------------------- plots

STYLE = {
    "honest": ("#222222", "o"),
    "offload_zerocopy": ("#1f77b4", "s"),
    "offload_naive": ("#aec7e8", "v"),
    "offload_swapin": ("#17becf", "^"),
    "compress_perread": ("#d62728", "D"),
    "compress_bulk": ("#ff9896", "P"),
    "cpu_compute": ("#9467bd", "X"),
    "recompute": ("#8c564b", "*"),
}


def plots(res: dict, out_dir) -> list[Path]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_dir = Path(out_dir)
    recs = [r for r in res["records"] if r["y_matches_honest"]]
    gpu = res["env"].get("gpu", "?")
    files = []
    kinds = sorted({r["state_kind"] for r in recs})
    chains = sorted({r["chains"] for r in recs})

    # 1) response time vs chain length, per method, window shaded
    fig, axes = plt.subplots(len(kinds), len(chains), figsize=(6.5 * len(chains), 4.8 * len(kinds)), squeeze=False)
    for i, kind in enumerate(kinds):
        for j, C in enumerate(chains):
            ax = axes[i][j]
            sel = [r for r in recs if r["state_kind"] == kind and r["chains"] == C and r["stride"] == 1
                   and r["method"] in STYLE and r["chain_length"] > 0]
            for m in STYLE:
                pts = sorted((r for r in sel if r["method"] == m), key=lambda r: r["chain_length"])
                if not pts:
                    continue
                Ls = [r["chain_length"] for r in pts]
                med = [r["timing_ms"]["median"] for r in pts]
                color, marker = STYLE[m]
                ax.plot(Ls, med, marker=marker, color=color, label=m, lw=1.6, ms=5)
                ax.fill_between(Ls, [r["timing_ms"]["p5"] for r in pts], [r["timing_ms"]["p95"] for r in pts],
                                color=color, alpha=0.15, lw=0)
            win = sorted((w for w in res.get("analysis", {}).get("windows", [])
                          if w["state_kind"] == kind and w["chains"] == C and w["chain_length"] > 0
                          and w.get("window_exists")), key=lambda w: w["chain_length"])
            if win:
                ax.fill_between([w["chain_length"] for w in win], [w["honest_p95_ms"] for w in win],
                                [w["best_full_cheat_p5_ms"] for w in win], color="#2ca02c", alpha=0.18,
                                label="deadline window (honest p95 .. best cheat p5)")
            ax.set_xscale("log", base=2)
            ax.set_yscale("log")
            ax.set_xlabel("chain length L (dependent reads per chain)")
            ax.set_ylabel("response time, ms (median; band = p5..p95)")
            ax.set_title(f"{kind} state, {C} chains")
            ax.grid(True, which="both", alpha=0.25)
            ax.legend(fontsize=7, loc="upper left")
    fig.suptitle(f"Memory challenge response time on {gpu} ({res['run_id']})", fontsize=10)
    fig.tight_layout()
    p = out_dir / f"{res['run_id']}_time_vs_length.png"
    fig.savefig(p, dpi=140)
    plt.close(fig)
    files.append(p)

    # 2) GPU memory freed vs extra response time (the cheater's trade-off)
    fig, axes = plt.subplots(1, len(kinds), figsize=(6.5 * len(kinds), 4.8), squeeze=False)
    for i, kind in enumerate(kinds):
        ax = axes[0][i]
        L = res["config"].get("partial_length")
        for C in chains:
            for fam, color in (("partial_offload", "#1f77b4"), ("partial_compress", "#d62728")):
                for s, ls in ((1, "-"), (32, "--")):
                    pts = sorted((r for r in recs if r["state_kind"] == kind and r["chains"] == C and r["method"] == fam
                                  and r["stride"] == s and "extra_ms_vs_honest" in r),
                                 key=lambda r: r["gpu_mem_freed_fraction"])
                    if not pts:
                        continue
                    ax.plot([r["extra_ms_vs_honest"]["median"] for r in pts],
                            [100 * r["gpu_mem_freed_fraction"] for r in pts], ls, marker="o", color=color,
                            alpha=1.0 if C == chains[0] else 0.55, ms=4,
                            label=f"{fam} C={C} {'1 chain/thread' if s == 1 else '1 chain/warp'}")
            for r in recs:
                if (r["state_kind"] == kind and r["chains"] == C and r["chain_length"] == L and r["stride"] == 1
                        and r["method"] in FULL_CHEATS and "extra_ms_vs_honest" in r):
                    color, marker = STYLE[r["method"]]
                    ax.scatter(r["extra_ms_vs_honest"]["median"], 100 * r["gpu_mem_freed_fraction"], color=color,
                               marker=marker, s=40, zorder=3, label=f"{r['method']} C={C}")
        ax.set_xscale("symlog", linthresh=0.01)
        ax.set_xlabel(f"extra response time vs honest, ms (median, L={L})")
        ax.set_ylabel("GPU memory freed, % of state")
        ax.set_title(f"{kind} state: cheater's trade-off")
        ax.grid(True, which="both", alpha=0.25)
        ax.legend(fontsize=6, loc="lower right")
    fig.suptitle(f"GPU memory freed vs extra time on {gpu} ({res['run_id']})", fontsize=10)
    fig.tight_layout()
    p = out_dir / f"{res['run_id']}_freed_vs_time.png"
    fig.savefig(p, dpi=140)
    plt.close(fig)
    files.append(p)
    return files


if __name__ == "__main__":
    path = Path(sys.argv[1] if len(sys.argv) > 1 else "results/latest.json")
    res = annotate(json.loads(path.read_text()))
    path.write_text(json.dumps(res, indent=1))
    for f in plots(res, path.parent):
        print(f)
