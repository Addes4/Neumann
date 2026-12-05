"""Fill the KEY:FINDINGS block at the top of the README from saved results only.

    python -m scripts.key_findings --readme README.md

Inputs: the whole T4 and H100 sweeps that neumann.game.discover() picks, results/game_latest.json (written by
`python -m neumann.game`), and the cross-GPU partial-offload analysis in results/analysis/.
"""

import argparse
import json
from pathlib import Path

from neumann.game import discover

MARKERS = ("<!-- KEY:FINDINGS -->", "<!-- /KEY:FINDINGS -->")
REPLICATES = Path("results/analysis/20261205_masked-partial-replicates.json")
PEER = Path("results/analysis/20261205_peer-partial.json")
REMASK = Path("results/analysis/20261205_peer-remask.json")
# Heading written after reading the generated report; the numbers under it are generated.
REMASK_HEADING = "A separate mask per GPU shrinks the NVLink hole under a tight deadline; a slower mask shrinks it further but slows honest use."
GENERAL_CODECS = ("zlib-6", "lzma-6", "zstd-3", "zstd-19", "lz4", "bf16_bytesplit_zstd-3")


def pct(value):
    return f"{100 * value:.1f}%"


def sweeps():
    out = {}
    for path in discover():
        result = json.loads(path.read_text())
        if result.get("sharded", {}).get("complete") and not result.get("quick"):
            gpu = result["env"]["gpu"].replace("NVIDIA ", "").replace(" 80GB HBM3", "")
            out.setdefault(gpu, (path, result))
    return out


def full_cheat_line(gpu, path, result):
    windows = [w for w in result["analysis"]["windows"] if "gap_ms" in w and not w["mask_rounds"]]
    longest = max(w["chain_length"] for w in windows)
    top = [w for w in windows if w["chain_length"] == longest]
    ratios = [w["window_ratio"] for w in top]
    gaps = [w["gap_ms"] for w in top]
    cheats = sorted({w["best_full_cheat"] for w in top})
    return (f"{gpu}, L = {longest}: the fastest full cheat's p5 is {min(ratios):.2f}–{max(ratios):.2f}x the honest p99 "
            f"(gap {min(gaps):.2f}–{max(gaps):.2f} ms; fastest: {', '.join(cheats)}; [{gpu} sweep](results/{path.name}))")


def masked_compression(result):
    rows = [c for c in result["compression"] if c.get("mask_rounds") and c.get("codec") in GENERAL_CODECS
            and c.get("ratio") is not None]
    return max(c["ratio"] for c in rows) if rows else None


def game_line(prefix):
    game = json.loads(Path("results/game_latest.json").read_text())
    lines = list(game.get("design_rule_summary", [])) + list(game.get("summary", []))
    return next((line for line in lines if line.startswith(prefix)), None)


def replicate_lines():
    analysis = json.loads(REPLICATES.read_text())
    rows = analysis["containers"]
    out = []
    for model in ("H100", "H200", "B200"):
        model_rows = [row for row in rows if row["gpu_model"] == model]
        if not model_rows:
            continue
        gpus = len({row["gpu_uuid"] for row in model_rows})
        parts = []
        for slack in ("0.05", "0.5"):
            found = [row["crossings"][slack]["p95"] for row in model_rows]
            finite = [item["share"] for item in found if item["status"] == "finite"]
            above = sum(item["status"] == "above_grid" for item in found)
            text = f"{pct(min(finite))}–{pct(max(finite))} at D + {slack} ms" if finite else f"none at D + {slack} ms"
            top = max((row for row in model_rows if row["crossings"][slack]["p95"]["status"] == "finite"),
                      key=lambda row: row["crossings"][slack]["p95"]["share"], default=None)
            if top is not None and top["honest_p99_ms"] > 1.2 * top["honest_median_ms"]:
                text += " (the top value is from a GPU whose slow honest tail loosened D)"
            if above:
                text += f" ({above} of {len(found)} cases still pass at the top of the tested grid)"
            parts.append(text)
        out.append(f"{model} ({gpus} GPUs): " + "; ".join(parts))
    repeats = {}
    for row in rows:
        if row["regime"] == "bandwidth" and row["mask_rounds"] == 1 and row["state_kind"] == "kv":
            repeats.setdefault(row["gpu_uuid"], []).append(row["crossings"]["0.05"]["p95"]["share"])
    repeats = {uuid: shares for uuid, shares in repeats.items() if len(shares) > 1 and None not in shares}
    spread = max((max(s) - min(s) for s in repeats.values()), default=None)
    return out, len(repeats), spread


def peer_best(rows, model, regime, mode, key, slack):
    """Crossings of the strongest warm mode (the one with the largest share) for one GPU model in the peer study."""
    from neumann.peer_partial_report import share_value

    by_warm = {}
    for row in rows:
        if row["gpu_model"] == model and row["regime"] == regime and mode in row["modes"]:
            by_warm.setdefault(row["warm"], []).append(row["modes"][mode][key][slack]["share"])
    if not by_warm:
        return None
    return max(by_warm.values(), key=lambda items: max(share_value(item) for item in items))


def peer_lines():
    """Hideable share on a second GPU over NVLink, strongest tested cheater per (GPU model, regime, mode)."""
    from neumann.peer_partial_report import range_text

    if not PEER.exists():
        return []
    rows = json.loads(PEER.read_text())["containers"]
    models = [model for model in ("H100", "H200", "B200") if any(row["gpu_model"] == model for row in rows)]

    def best(model, regime, mode, key, slack):
        return peer_best(rows, model, regime, mode, key, slack)

    def per_model(regime, mode, key, slack):
        parts = []
        for model in models:
            items = best(model, regime, mode, key, slack)
            if items:
                parts.append(f"{model} {range_text(items)}")
        return ", ".join(parts)

    pairs = ", ".join(f"{model} {len({tuple(row['gpu_uuids']) for row in rows if row['gpu_model'] == model})}"
                      for model in models)
    whole = all(row["modes"][mode]["crossings"]["0.5"]["share"]["status"] == "above_grid"
                and row["modes"][mode]["crossings"]["0.5"]["share"]["last_pass"] == 1.0
                for row in rows if row["regime"] == "latency" for mode in row["modes"])
    ratios = [row["modes"]["idle"]["best_median_ratio"] for row in rows
              if row["regime"] == "bandwidth" and "best_median_ratio" in row["modes"].get("idle", {})]
    return [f"GPU pairs measured: {pairs}",
            "Latency regime, D + 0.05 ms: " + per_model("latency", "idle", "crossings", "0.05")
            + " with the lender idle; " + per_model("latency", "busy", "crossings", "0.05")
            + " with both GPUs challenged at once"
            + ("; at D + 0.5 ms the whole state can sit on the peer" if whole else ""),
            "Bandwidth regime, D + 0.05 ms, lender idle: " + per_model("bandwidth", "idle", "crossings", "0.05")
            + " against the standalone honest deadline D; "
            + per_model("bandwidth", "idle", "crossings_interleaved", "0.05")
            + " against D_int, the p99 of honest runs interleaved with the cheats"
            + (f". The peer adds read bandwidth: the cheat's median falls to {min(ratios):.2f}x the honest median"
               if ratios and min(ratios) < 1 else ""),
            "Bandwidth regime, both GPUs challenged at once, D_int + 0.05 ms: "
            + per_model("bandwidth", "busy", "crossings_interleaved", "0.05")
            + " (the lending GPU must also meet its own deadline)"]


def remask_lines():
    """Per-GPU masks against peer lending, both GPUs challenged at once, from the peer-remask analysis."""
    from neumann.peer_remask_report import range_text, share_text

    if not REMASK.exists():
        return []
    data = json.loads(REMASK.read_text())
    rows = [row for row in data["rows"] if row["mode"] == "busy"]

    def cell(model, regime, case, rounds, key):
        found = [row["crossings"][key] for row in rows if row["gpu"] == model and row["regime"] == regime
                 and row["case"] == case and row["mask_rounds"] == rounds]
        return range_text([share_text(item) for item in found]) if found else None

    def per_model(regime, case, rounds, key):
        parts = [f"{model} {text}" for model in ("H100", "H200", "B200")
                 if (text := cell(model, regime, case, rounds, key))]
        return ", ".join(parts)

    def lender_fails(regime, key="D_int+0.05"):
        """Every shared-raw-copy row fails at share 0 because the lending GPU misses its own deadline."""
        found = [row for row in rows if row["regime"] == regime and row["case"] == "raw" and row["mask_rounds"] == 1]
        slack = float(key.split("+")[1])
        return bool(found) and all(row["crossings"][key]["status"] == "below_grid" and row["points"][0]["share"] == 0
                                   and row["points"][0]["peer_p95_ms"] - row["deadlines_ms"]["D_int"]["gpu1"] > slack
                                   for row in found)

    def item4_gap(regime):
        """Explain a same-mask value below item 4's range for the same GPU model (both GPUs challenged, D_int + 0.05)."""
        from neumann.peer_partial_report import range_text as peer_range, share_value

        if regime != "bandwidth" or not PEER.exists():
            return ""
        peer_rows = json.loads(PEER.read_text())["containers"]
        notes = []
        for row in rows:
            found = row["crossings"]["D_int+0.05"]
            if row["regime"] != regime or row["case"] != "same" or row["mask_rounds"] != 1 or found["status"] != "finite":
                continue
            items = peer_best(peer_rows, row["gpu"], regime, "busy", "crossings_interleaved", "0.05")
            finite = [share_value(item) for item in items or [] if item["status"] == "finite"]
            if finite and found["share"] < min(finite):
                notes.append(f"below item 4's {peer_range(items)} for {row['gpu']}: a different single pair, a coarser "
                             f"share grid that passes at {100 * found['last_pass']:.0f}% and misses at "
                             f"{100 * found['next_fail']:.0f}%, and GPU 0 reading GPU 1's existing copy rather than a "
                             "separate slice")
        return "".join(f" ({note})" for note in notes)

    lines = []
    for regime in ("bandwidth", "latency"):
        same, different, raw = (per_model(regime, case, 1, "D_int+0.05") for case in ("same", "different", "raw"))
        if lender_fails(regime):
            raw = ("fails outright: the lending GPU, rebuilding its own mask on every read, misses its own deadline "
                   "before any memory is shared")
        if same and different:
            lines.append(f"{regime.capitalize()} regime, D_int + 0.05 ms: same mask {same}{item4_gap(regime)}; own mask "
                         f"per GPU, converted on every read, {different}" + (f"; one shared unmasked copy, each GPU "
                                                                              f"rebuilding its own mask, {raw}" if raw else ""))
    loose = "; ".join(f"{regime} {text}" for regime in ("bandwidth", "latency")
                      if (text := per_model(regime, "different", 1, "D_int+0.5")))
    if loose:
        lines.append(f"Own mask per GPU at D_int + 0.5 ms: {loose}")
    slow = [(rounds, per_model("bandwidth", "different", rounds, "D_int+0.05"),
             per_model("bandwidth", "different", rounds, "D_int+0.5"))
            for rounds in sorted({row["mask_rounds"] for row in rows if row["mask_rounds"] > 1})]
    speeds = data.get("mask_stream", {})
    for rounds, tight, wide in slow:
        if tight:
            cost = range_text([f"{100 * v:.0f}%" for key, values in speeds.items() if key.endswith(f"_R{rounds}")
                               for v in values])
            lines.append(f"Slower mask, R = {rounds}, own mask per GPU, bandwidth regime: {tight} at D_int + 0.05 ms, "
                         f"{wide} at D_int + 0.5 ms" + (f"; reading and unmasking the state then runs at {cost} of memory bandwidth"
                                                        if cost else ""))
    return lines


def build():
    found = sweeps()
    lines = []
    full = [full_cheat_line(gpu, *found[gpu]) for gpu in ("H100", "Tesla T4") if gpu in found]
    lines.append("1. **Moving or compressing the whole state gets caught.**")
    lines += [f"   - {item}." for item in full]
    h100 = found.get("H100")
    ratio = masked_compression(h100[1]) if h100 else None
    mask_cost = game_line("Cost to the honest prover")
    mask_text = "2. **The mask makes compression useless.** "
    if ratio is not None:
        mask_text += f"General-purpose codecs compress masked state at most {ratio:.4f}x on H100. "
    if mask_cost:
        mask_text += mask_cost
    lines.append(mask_text.strip())
    replicate, repeat_count, spread = replicate_lines()
    lines.append("3. **A small slice can hide in host RAM, and the machine sets how much.** Largest share of the state a "
                 "cheater can keep in host RAM while its p95 still meets the deadline (D = honest p99 on the same GPU), "
                 f"over every state, regime and mask setting ([analysis]({REPLICATES})):")
    lines += [f"   - {item}." for item in replicate]
    if repeat_count:
        lines.append(f"   - Measured twice on the same GPU ({repeat_count} GPUs), the crossing moved by at most "
                     f"{100 * spread:.2f} percentage points.")
    peer = peer_lines()
    number = 4
    if peer:
        lines.append(f"{number}. **A second GPU over NVLink is a larger hole than host RAM when the deadline is loose.** Largest share of GPU 0's "
                     "state that can sit in a second GPU's memory, read over NVLink, while GPU 0's p95 still meets the "
                     "deadline; strongest tested cheater per case, usually the one that keeps its NVLink path warm "
                     f"([report](docs/peer-partial-report.md)):")
        lines += [f"   - {item}." for item in peer]
        number += 1
    remask = remask_lines()
    if remask:
        lines.append(f"{number}. **{REMASK_HEADING}** Same measure, both GPUs challenged at once, GPU 0 reading from "
                     "GPU 1's existing copy so the pair saves memory; one GPU pair per model and regime, mask rounds "
                     "R = 1 unless stated; values below 1%, the smallest tested share, are interpolated; the same-mask "
                     "baseline is its own run and differs from item 4 "
                     "([report](docs/peer-remask-report.md)):")
        lines += [f"   - {item}." for item in remask]
        number += 1
    spot = game_line("Above that, chain spot checks")
    if spot:
        lines.append(f"{number}. **Above the hideable slice, spot checks give proof.** "
                     + spot.replace("Above that, chain", "Chain", 1))
        number += 1
    lines.append(f"{number}. **Timing precision is the deciding parameter.** The slack between D + 0.05 ms and "
                 f"D + 0.5 ms moves the hideable share by several times (items 3 to {number - 2 if spot else number - 1}), "
                 "so the deadline and the "
                 "verifier's position matter more than any economic input (see the design rule below).")
    return "\n".join(lines)


def fill(readme, body):
    text = readme.read_text()
    start, end = MARKERS
    head, rest = text.split(start, 1)
    _, tail = rest.split(end, 1)
    readme.write_text(head + start + "\n" + body + "\n" + end + tail)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--readme", type=Path)
    arguments = parser.parse_args(argv)
    body = build()
    print(body)
    if arguments.readme:
        fill(arguments.readme, body)
        print("filled", arguments.readme)


if __name__ == "__main__":
    main()
