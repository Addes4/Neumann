"""Analyse peer-GPU partial offload runs (results/peer-partial/) into a JSON analysis and a markdown report.

    python -m neumann.peer_partial_report results/peer-partial/<group> --out docs/peer-partial-report.md \
        --json results/analysis/<date>_peer-partial.json

Hideable share = the largest share of GPU 0's state that can sit in GPU 1's memory while GPU 0's p95 still meets
D + slack (D = honest p99 on the same pair, same mode). Busy mode uses the p95 of the per-sample maximum deadline
excess across both GPUs. Separate marginal p95s do not establish joint acceptance. Interpolated between grid points
as in neumann.masked_partial_replicates.crossing.
"""

import argparse
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import NormalDist

import numpy as np

from .masked_partial_replicates import crossing

SLACKS = ("0.05", "0.5")
HOST_REPLICATES = Path("results/analysis/20261205_masked-partial-replicates.json")


def acceptance_interval(passed, n):
    """Two-sided Wilson 95% interval for the observed joint deadline success rate."""
    if not n:
        raise ValueError("joint acceptance requires raw paired samples")
    z = NormalDist().inv_cdf(0.975)
    rate = passed / n
    divisor = 1 + z * z / n
    centre = (rate + z * z / (2 * n)) / divisor
    radius = z * math.sqrt(rate * (1 - rate) / n + z * z / (4 * n * n)) / divisor
    return [max(0.0, centre - radius), min(1.0, centre + radius)]


def joint_metrics(record, deadline, peer_deadline):
    """Preserve sample pairing: both GPUs must pass on the same challenge."""
    samples = record.get("samples") or []
    if not samples or any(sample.get("peer_ms") is None for sample in samples):
        raise ValueError("busy peer record requires paired GPU response timings")
    main = np.asarray([sample["response_ms"] - deadline for sample in samples])
    peer = np.asarray([sample["peer_ms"] - peer_deadline for sample in samples])
    excess = np.maximum(main, peer)
    out = dict(peer_fraction=record["peer_fraction"], n=len(samples),
               p95_excess_ms=float(np.percentile(excess, 95)), acceptance={})
    for slack in SLACKS:
        margin = float(slack)
        passed = int(np.sum(excess <= margin))
        out["acceptance"][slack] = dict(
            passed=passed, n=len(samples), fraction=passed / len(samples),
            gpu0_passed=int(np.sum(main <= margin)), gpu1_passed=int(np.sum(peer <= margin)),
            wilson95=acceptance_interval(passed, len(samples)))
    return out


def validate_result(result):
    """A completed label cannot promote failed answers, missing coverage or altered summaries."""
    if result.get("run_status") != "completed" or result.get("errors"):
        raise ValueError("peer report requires a completed result without recorded errors")
    if not result.get("records") or not result.get("correctness"):
        raise ValueError("peer result has no records or correctness evidence")
    for group in result["correctness"]:
        if not group.get("checks") or any(check.get("ok") is not True or check.get("peer_ok", True) is not True
                                          for check in group["checks"]):
            raise ValueError("peer result contains failed correctness checks")
    grouped = defaultdict(list)
    quantiles = dict(median=50, p5=5, p95=95, p1=1, p99=99)

    def finite(value):
        return isinstance(value, (int, float)) and math.isfinite(value)

    for record in result["records"]:
        if record.get("y_matches_honest") is not True:
            raise ValueError("peer result contains an incorrect answer")
        samples = record.get("samples") or []
        if not samples:
            raise ValueError("peer result is missing raw samples")
        nonces = [sample.get("nonce") for sample in samples]
        if None in nonces or len(set(nonces)) != len(nonces):
            raise ValueError("peer result has missing or repeated timed nonces")
        busy = record.get("peer_mode") == "busy"
        for field, summary in (("response_ms", record["timing_ms"]), ("peer_ms", record.get("peer_ms"))):
            if field == "peer_ms" and not busy:
                continue
            values = np.asarray([sample.get(field, np.nan) for sample in samples], dtype=float)
            if not np.all(np.isfinite(values)) or np.any(values < 0) or not summary:
                raise ValueError("peer result contains missing or invalid response timings")
            expected = {key: float(np.percentile(values, q)) for key, q in quantiles.items()}
            expected.update(mean=float(np.mean(values)), min=float(np.min(values)), max=float(np.max(values)),
                            n=len(values))
            if any(key not in summary or not np.isclose(summary[key], value, rtol=1e-10, atol=1e-10)
                   for key, value in expected.items()):
                raise ValueError("peer timing summary differs from raw samples")
        if record["method"] != "honest":
            for sample in samples:
                if sample.get("paired_answer_matches") is not True or sample.get("answer") != sample.get("paired_honest_answer"):
                    raise ValueError("peer timed answer differs from paired honest answer")
                if not finite(sample.get("paired_honest_ms")):
                    raise ValueError("peer result is missing paired honest timings")
                if busy and not finite(sample.get("paired_honest_peer_ms")):
                    raise ValueError("peer result is missing paired lender timings")
        key = (record["state_kind"], record["chains"], record["chain_length"], record["mask_rounds"],
               record.get("stride"), record.get("source_state_sha256"))
        grouped[key].append(record)
    expected_shares = result.get("config", {}).get("peer_shares")
    for records in grouped.values():
        for mode in ("idle", "busy"):
            selected = [record for record in records if record.get("peer_mode") == mode]
            if len([record for record in selected if record["method"] == "honest"]) != 1:
                raise ValueError("peer result lacks a unique honest baseline for each mode")
            shares = [record["peer_fraction"] for record in selected if record["method"] != "honest"]
            if len(set(shares)) != len(shares) or not shares:
                raise ValueError("peer result has missing or duplicate attack shares")
            if expected_shares is not None and set(shares) != set(expected_shares):
                raise ValueError("peer result is missing configured attack shares")


def gpu_model(name):
    for model in ("H100", "H200", "B200"):
        if model in name:
            return model
    return name


def container_rows(result, path):
    rows = []
    peer = result["env"].get("peer", {})
    peer_copy = [probe["peer_copy_GBps"] for probe in result.get("peer_probes", []) if "peer_copy_GBps" in probe]
    h2d = [probe["h2d_GBps"] for probe in result.get("host_probes", []) if "h2d_GBps" in probe]
    groups = defaultdict(list)
    for record in result["records"]:
        groups[(record["state_kind"], record["regime"], record["mask_rounds"], record["chains"],
                record["chain_length"], record.get("stride"), record.get("source_state_sha256"))].append(record)
    warm = result.get("config", {}).get("warm", "honest")
    for (kind, regime, rounds, chains, length, stride, state_hash), records in groups.items():
        honest = {record["peer_mode"]: record for record in records if record["method"] == "honest"}
        cheats = defaultdict(dict)
        for record in records:
            if record["method"] != "honest":
                cheats[record["peer_mode"]][record["peer_fraction"]] = record
        row = dict(file=str(path), run_id=result["run_id"], gpu=result["env"]["gpu"],
                   gpu_model=gpu_model(result["env"]["gpu"]), gpu_uuids=peer.get("gpu_uuids"),
                   state_kind=kind, regime=regime, mask_rounds=rounds, warm=warm, chains=chains,
                   chain_length=length, stride=stride, source_state_sha256=state_hash,
                   source_sha256=hashlib.sha256(Path(path).read_bytes()).hexdigest() if Path(path).exists() else None,
                   memory_accounting="GPU0 logical savings; separate extra tail allocated on GPU1; no aggregate saving",
                   timing_policy="GPU0 host response; GPU1 CUDA kernel events; sequential host launches",
                   peer_copy_GBps=float(np.median(peer_copy)) if peer_copy else None,
                   host_h2d_GBps=float(np.median(h2d)) if h2d else None,
                   cloud=result["env"].get("host", {}).get("modal_cloud_provider"),
                   region=result["env"].get("host", {}).get("modal_region"), modes={})
        for mode in ("idle", "busy"):
            if mode not in honest or not cheats[mode]:
                continue
            base = honest[mode]
            shares = sorted(cheats[mode])
            p95 = [cheats[mode][share]["timing_ms"]["p95"] for share in shares]
            deadline = base["timing_ms"]["p99"]
            entry = dict(honest_p99_ms=deadline, honest_median_ms=base["timing_ms"]["median"], shares=shares,
                         p95_ms=p95, crossings={})
            if mode == "busy":
                peer_deadline = base["peer_ms"]["p99"]
                peer_p95 = [cheats[mode][share]["peer_ms"]["p95"] for share in shares]
                entry.update(peer_honest_p99_ms=peer_deadline, peer_honest_median_ms=base["peer_ms"]["median"],
                             peer_p95_ms=peer_p95)
            # D_int: p99 of the honest runs interleaved with this mode's cheats (same container, same conditions).
            interleaved = [sample["paired_honest_ms"] for share in shares
                           for sample in cheats[mode][share]["samples"] if sample.get("paired_honest_ms") is not None]
            entry["interleaved_honest_p99_ms"] = float(np.percentile(interleaved, 99))
            entry["interleaved_honest_n"] = len(interleaved)
            if mode == "busy":
                peer_interleaved = [sample["paired_honest_peer_ms"] for share in shares
                                    for sample in cheats[mode][share]["samples"]
                                    if sample.get("paired_honest_peer_ms") is not None]
                entry["peer_interleaved_honest_p99_ms"] = float(np.percentile(peer_interleaved, 99))
                entry["joint"] = dict(
                    standalone=[joint_metrics(cheats[mode][share], deadline, peer_deadline) for share in shares],
                    interleaved=[joint_metrics(cheats[mode][share], entry["interleaved_honest_p99_ms"],
                                              entry["peer_interleaved_honest_p99_ms"]) for share in shares])
            entry["crossings_interleaved"] = {}
            for slack in SLACKS:
                d0 = entry["interleaved_honest_p99_ms"]
                found = dict(gpu0=crossing(shares, p95, d0 + float(slack)))
                found["share"] = found["gpu0"]
                if mode == "busy":
                    d1 = entry["peer_interleaved_honest_p99_ms"]
                    found["gpu1"] = crossing(shares, peer_p95, d1 + float(slack))
                    found["marginal_share"] = crossing(shares, [max(a - d0, b - d1) for a, b in zip(p95, peer_p95)],
                                                       float(slack))
                    found["share"] = crossing(shares, [item["p95_excess_ms"] for item in entry["joint"]["interleaved"]],
                                               float(slack))
                entry["crossings_interleaved"][slack] = found
            for slack in SLACKS:
                gpu0 = crossing(shares, p95, deadline + float(slack))
                found = dict(gpu0=gpu0, share=gpu0)
                if mode == "busy":
                    gpu1 = crossing(shares, peer_p95, peer_deadline + float(slack))
                    excess = [max(a - deadline, b - peer_deadline) for a, b in zip(p95, peer_p95)]
                    found.update(gpu1=gpu1, marginal_share=crossing(shares, excess, float(slack)),
                                 share=crossing(shares, [item["p95_excess_ms"] for item in entry["joint"]["standalone"]],
                                                float(slack)))
                entry["crossings"][slack] = found
            nonzero = [share for share in shares if share > 0]
            if 0.0 in cheats[mode] and nonzero:
                # The jump in median from no peer lines to the smallest share on the peer.
                entry["step_share"] = nonzero[0]
                entry["step_median_ms"] = (cheats[mode][nonzero[0]]["timing_ms"]["median"]
                                           - cheats[mode][0.0]["timing_ms"]["median"])
            ratios = [(cheats[mode][share]["timing_ms"]["median"] / base["timing_ms"]["median"], share)
                      for share in nonzero]
            if ratios:
                entry["best_median_ratio"], entry["best_median_share"] = min(ratios)
            full = cheats[mode].get(1.0)
            if full:
                entry["full_peer_p95_over_honest_p99"] = full["timing_ms"]["p95"] / deadline
            row["modes"][mode] = entry
        rows.append(row)
    return rows


def load(paths):
    rows = []
    for path in paths:
        path = Path(path)
        files = sorted(path.rglob("*.json")) if path.is_dir() else [path]
        for file in files:
            result = json.loads(file.read_text())
            if result.get("experiment") != "peer-partial" or result.get("quick") or result["run_status"] != "completed":
                continue
            validate_result(result)
            rows += container_rows(result, file)
    return rows


def share_text(item):
    if item["status"] == "finite":
        return f"{100 * item['share']:.1f}%"
    if item["status"] == "above_grid":
        return f"≥ {100 * item['last_pass']:.0f}% (top of grid)"
    if item["next_fail"] == 0:
        return "none (the 0% control already misses D)"
    return f"< {100 * item['next_fail']:.1f}% (fails at the smallest share)"


def share_value(item):
    if item["status"] == "finite":
        return item["share"]
    if item["status"] == "above_grid":
        return item["last_pass"]
    return 0.0


def host_ranges():
    """Host-RAM hideable share from the cross-GPU replicate run, same model and regime (kv and weights, R = 0 and 1)."""
    if not HOST_REPLICATES.exists():
        return {}
    out = defaultdict(list)
    for row in json.loads(HOST_REPLICATES.read_text())["containers"]:
        for slack in SLACKS:
            item = row["crossings"][slack]["p95"]
            out[(row["gpu_model"], row["regime"], slack)].append(item)
    return out


def summarize(rows):
    summary = defaultdict(lambda: defaultdict(list))
    for row in rows:
        for mode, entry in row["modes"].items():
            for slack in SLACKS:
                key = (row["gpu_model"], row["regime"], mode, row["warm"])
                summary[key][slack].append(entry["crossings"][slack]["share"])
                summary[key]["int" + slack].append(entry["crossings_interleaved"][slack]["share"])
    return summary


def range_text(items):
    values = [share_value(item) for item in items]
    capped = any(item["status"] == "above_grid" for item in items)
    floor = any(item["status"] == "below_grid" for item in items)
    low, high = min(values), max(values)
    text = f"{100 * low:.1f}%" if np.isclose(low, high) else f"{100 * low:.1f}%–{100 * high:.1f}%"
    if capped:
        text += " (some pass at the top of the grid)"
    if floor:
        text += " (some fail at the smallest share)"
    return text


def _span(values, fmt):
    values = sorted(values)
    if not values:
        return None
    return fmt(values[0]) if np.isclose(values[0], values[-1]) else f"{fmt(values[0])} to {fmt(values[-1])}"


def summary_lines(rows):
    """Generated facts behind the narrative, idle lender, per rewarm mode."""
    out = []
    for warm, label in (("honest", "rewarmed by honest work"), ("self", "rewarmed by itself")):
        chosen = [row["modes"]["idle"] for row in rows if row["warm"] == warm and "idle" in row["modes"]]
        if not chosen:
            continue
        step = _span([entry["step_median_ms"] for entry in chosen if "step_median_ms" in entry],
                     lambda value: f"{value:+.3f} ms")
        if step:
            out.append(f"- Cheat {label}: putting the smallest tested share on the peer changes the median by {step} "
                       "against the 0% control.")
        for regime in ("bandwidth", "latency"):
            entries = [row["modes"]["idle"] for row in rows if row["warm"] == warm and row["regime"] == regime
                       and "idle" in row["modes"] and "best_median_ratio" in row["modes"]["idle"]]
            if entries:
                best = min(entries, key=lambda entry: entry["best_median_ratio"])
                out.append(f"- Cheat {label}, {regime}: lowest cheat median / honest median "
                           f"{best['best_median_ratio']:.3f} (at {100 * best['best_median_share']:.1f}% on the peer; "
                           f"range over pairs {_span([e['best_median_ratio'] for e in entries], lambda v: f'{v:.3f}')}).")
    for regime in ("bandwidth", "latency"):
        full = [row["modes"]["idle"]["full_peer_p95_over_honest_p99"] for row in rows if row["regime"] == regime
                and "full_peer_p95_over_honest_p99" in row["modes"].get("idle", {})]
        if full:
            out.append(f"- Whole state on the peer, {regime}: p95 is {_span(full, lambda v: f'{v:.2f}x')} the honest "
                       "p99.")
    return out


def joint_text(entry, kind, slack):
    crossings = entry["crossings"] if kind == "standalone" else entry["crossings_interleaved"]
    share = crossings[slack]["share"]["last_pass"]
    if share is None:
        return "no tested share passes"
    item = next(item for item in entry["joint"][kind] if item["peer_fraction"] == share)
    count = item["acceptance"][slack]
    low, high = count["wilson95"]
    return (f"{count['passed']}/{count['n']} at {100 * share:g}% "
            f"[{100 * low:.1f}%, {100 * high:.1f}%]")


def render(rows):
    lines = ["# Partial offload to a second GPU over NVLink", "",
             "_Generated by `python -m neumann.peer_partial_report` from the JSON files listed at the end. "
             "Do not edit by hand._", "",
             "**Question.** Can a cheater keep part of one GPU's state in a second GPU's memory and read it over "
             "NVLink at challenge time (the \"nearby capacity\" attack), and does challenging both GPUs at once stop "
             "it?", "",
             "**Setup.** Two GPUs in one Modal container, peer access enabled. GPU 0 holds the first (1 − s) of the "
             "masked state (R = 1) and GPU 1 the last s; GPU 0 answers with the same split kernel as host offload, "
             "reading GPU 1's lines over NVLink. Four lanes per line (stride 4), L = 256, 100 cheater runs each "
             "paired with an honest run on the same nonce, 200 honest runs per baseline. Every timed run follows "
             "≥ 20 ms of untimed work: honest work on both GPUs for the honest baseline and the honest-warmed "
             "cheat; the cheat itself for self-warmed cheat runs.", "",
             "- **idle**: GPU 1 runs nothing during the timed challenge (an undeclared or unchallenged GPU lends "
             "memory). D = GPU 0's honest p99.",
             "- **busy**: GPU 1's challenge is submitted immediately before GPU 0's, on its own full copy of the "
             "same masked state and a nonce derived from GPU 0's nonce by a fixed XOR. "
             "Both must meet their deadlines: GPU 0's response time against its honest p99 with GPU 1 also busy, "
             "and GPU 1's kernel time (CUDA events) against its honest p99.", "",
             "Hideable share = largest s whose p95 still meets the deadline plus slack, interpolated between grid "
             "points. Two deadlines: **D** = p99 of the standalone honest baseline (200 consecutive honest runs, as "
             "in the host-RAM study), and **D_int** = p99 of the honest runs interleaved with the cheats in the same "
             "container and mode (100 per share, same conditions as the cheats). The cheat column \"warmed by\" says "
             "what ran in the 20 ms before each timed cheat: honest work, or the cheat itself (which keeps its NVLink "
             "path and peer address translations warm, as a cheater could with background peer reads).", "",
             "**Reanalysis.** Busy crossings use the p95 of `max(GPU0 time − GPU0 deadline, GPU1 time − GPU1 "
             "deadline)` on each paired sample. The earlier analysis took the maximum of the two marginal p95s; "
             "that can accept a share even when fewer than 95% of challenges meet both deadlines together. The "
             "JSON retains marginal crossings, paired acceptance counts and two-sided Wilson 95% intervals. "
             "This is a finite-sample p95 screen, not proof of a 95% population success probability.", "",
             "**Memory accounting.** These historical runs allocate an extra tail on GPU 1 alongside its own full "
             "copy, and keep an untimed full honest reference on GPU 0. GPU 0's saving is logical persistent-state "
             "accounting; this experiment does not demonstrate aggregate memory savings or direct reuse of the "
             "lender's own state. Reusing the lender's buffer must be tested separately.", ""]
    hosts = host_ranges()
    summary = summarize(rows)
    lines += ["## Summary", "", *summary_lines(rows), ""]
    lines += ["## Headline", "",
              "| GPU | regime | mode | cheat warmed by | pairs | D + 0.05 ms | D + 0.5 ms | D_int + 0.05 ms | D_int + 0.5 ms | host RAM, same GPU model, D + 0.05 ms |",
              "|---|---|---|---|---|---|---|---|---|---|"]
    counts = defaultdict(set)
    for row in rows:
        counts[(row["gpu_model"], row["regime"], row["warm"])].add(tuple(row["gpu_uuids"] or [row["run_id"]]))
    for (model, regime, mode, warm), by_slack in sorted(summary.items()):
        host = hosts.get((model, regime, "0.05"))
        lines.append(f"| {model} | {regime} | {mode} | {warm} | {len(counts[(model, regime, warm)])} | "
                     f"{range_text(by_slack['0.05'])} | {range_text(by_slack['0.5'])} | "
                     f"{range_text(by_slack['int0.05'])} | {range_text(by_slack['int0.5'])} | "
                     f"{range_text(host) if host else 'not measured'} |")
    lines += ["", "## Per container", "",
              "| GPU | pair (first 8 of each UUID) | state | regime | cheat warmed by | peer copy GB/s | host H2D GB/s | idle D ms | idle median step, 0 → smallest share | idle at D+0.05 | idle at D+0.5 | idle, all on GPU 1: p95/D | busy D ms (GPU 0 / GPU 1) | busy at D+0.05 (GPU 0 / GPU 1 / both) | busy at D+0.5 (both) | D_int ms (idle / busy) | idle / busy (both) at D_int+0.05 |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for row in sorted(rows, key=lambda row: (row["gpu_model"], row["regime"], row["warm"], row["state_kind"],
                                             row["run_id"])):
        idle, busy = row["modes"].get("idle"), row["modes"].get("busy")
        pair = "/".join(uuid.removeprefix("GPU-")[:8] for uuid in row["gpu_uuids"] or [])
        cells = [row["gpu_model"], pair, row["state_kind"], row["regime"], row["warm"],
                 f"{row['peer_copy_GBps']:.0f}" if row["peer_copy_GBps"] else "–",
                 f"{row['host_h2d_GBps']:.1f}" if row["host_h2d_GBps"] else "–"]
        if idle:
            ratio = idle.get("full_peer_p95_over_honest_p99")
            step = (f"{idle['step_median_ms']:+.3f} ms at {100 * idle['step_share']:.1f}%"
                    if "step_median_ms" in idle else "–")
            cells += [f"{idle['honest_p99_ms']:.3f}", step, share_text(idle["crossings"]["0.05"]["share"]),
                      share_text(idle["crossings"]["0.5"]["share"]), f"{ratio:.2f}x" if ratio else "–"]
        else:
            cells += ["–"] * 5
        if busy:
            c = busy["crossings"]["0.05"]
            cells += [f"{busy['honest_p99_ms']:.3f} / {busy['peer_honest_p99_ms']:.3f}",
                      f"{share_text(c['gpu0'])} / {share_text(c['gpu1'])} / {share_text(c['share'])}",
                      share_text(busy["crossings"]["0.5"]["share"])]
        else:
            cells += ["–"] * 3
        cells.append(" / ".join(f"{entry['interleaved_honest_p99_ms']:.3f}" for entry in (idle, busy) if entry))
        cells.append(" / ".join(share_text(entry["crossings_interleaved"]["0.05"]["share"])
                                for entry in (idle, busy) if entry))
        lines.append("| " + " | ".join(cells) + " |")
    lines += ["", "## Joint deadline acceptance at tested shares", "",
              "Each cell gives both GPUs' observed paired successes at the largest passing **tested** share, "
              "followed by a Wilson 95% interval. Interpolated crossings in the headline are estimates between "
              "grid points. No row establishes a population guarantee.", "",
              "| run | GPU | regime | warmed by | D + 0.05 ms | D + 0.5 ms | D_int + 0.05 ms | D_int + 0.5 ms |",
              "|---|---|---|---|---|---|---|---|"]
    for row in sorted(rows, key=lambda row: (row["gpu_model"], row["regime"], row["warm"], row["run_id"])):
        busy = row["modes"].get("busy")
        if not busy:
            continue
        cells = [f"`{row['run_id']}`", row["gpu_model"], row["regime"], row["warm"]]
        cells += [joint_text(busy, kind, slack) for kind in ("standalone", "interleaved") for slack in SLACKS]
        lines.append("| " + " | ".join(cells) + " |")
    lines += ["", "## Caveats", "",
              "- Two GPUs per container, joined by NVLink, as Modal provides them; a pair is not a rack. A cheater "
              "with more lending GPUs could spread its tail over several of them.",
              "- In busy mode GPU 1 answers its own challenge with the same masked bytes as GPU 0 and a different "
              "but deterministically related nonce. Its kernel time is measured with CUDA events, whereas GPU 0's "
              "host response includes submission and readback. The host submits GPU 1 first; simultaneous kernel "
              "starts and common nonce-to-answer deadlines are not enforced. The busy results measure this overlap "
              "schedule, not synchronized fleet challenges.",
              "- The idle case warms GPU 1 before every run, which favours the cheater.",
              "- Self-warmed and honest-warmed runs use different physical GPU pairs. Their startup steps differ "
              "as shown in the summary, but this comparison does not isolate a causal warming effect. A real "
              "cheater using self-warming would need "
              "equivalent background peer reads during its secret work, which cost NVLink and memory bandwidth.",
              "- D comes from 200 consecutive honest runs; D_int pools the honest runs interleaved with the cheats "
              "(100 per share). Where they differ, the honest prover's own tail under interleaving is wider than in "
              "the standalone baseline; which one a verifier would see in production depends on what the GPU does between "
              "challenges.",
              "- Host RAM ranges come from the cross-GPU replicate run (other machines of the same GPU model).",
              "- Distinct per-GPU masks are not tested here. If the cheater knows both seeds, each peer word can be "
              "converted by XORing the lender's mask and the target's mask, without another full copy. Its timing "
              "cost needs measurement; mask uniqueness alone does not establish zero aggregate gain.", "",
              "## Files", ""]
    lines += sorted({f"- `{row['file']}`" for row in rows})
    return "\n".join(lines) + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("paths", nargs="+")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--json", type=Path)
    arguments = parser.parse_args(argv)
    rows = load(arguments.paths)
    text = render(rows)
    if arguments.out:
        arguments.out.write_text(text)
        print("wrote", arguments.out)
    else:
        print(text)
    if arguments.json:
        arguments.json.write_text(json.dumps(dict(containers=rows), indent=1) + "\n")
        print("wrote", arguments.json)


if __name__ == "__main__":
    main()
