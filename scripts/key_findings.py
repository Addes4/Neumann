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


def peer_lines():
    """Hideable share on a second GPU over NVLink, strongest tested cheater per (GPU model, regime, mode)."""
    from neumann.peer_partial_report import range_text, share_value

    if not PEER.exists():
        return []
    rows = json.loads(PEER.read_text())["containers"]
    models = [model for model in ("H100", "H200", "B200") if any(row["gpu_model"] == model for row in rows)]

    def best(model, regime, mode, key, slack):
        by_warm = {}
        for row in rows:
            if row["gpu_model"] == model and row["regime"] == regime and mode in row["modes"]:
                by_warm.setdefault(row["warm"], []).append(row["modes"][mode][key][slack]["share"])
        if not by_warm:
            return None
        return max(by_warm.values(), key=lambda items: max(share_value(item) for item in items))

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
    spot = game_line("Above that, chain spot checks")
    if spot:
        lines.append(f"{number}. **Above that slice, spot checks give proof.** "
                     + spot.replace("Above that, chain", "Chain", 1))
        number += 1
    lines.append(f"{number}. **Timing precision is the deciding parameter.** The slack between D + 0.05 ms and "
                 "D + 0.5 ms moves the hideable share by several times (items 3 and 4), so the deadline and the "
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
