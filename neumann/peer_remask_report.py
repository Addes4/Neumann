"""Does a per-GPU mask stop peer lending? Summary of saved `neumann.peer_remask` runs only.

For each container, case (same / different / raw), mask rounds R, regime and lender mode (idle / busy), the hideable
share is the largest grid share whose p95 still meets the deadline (interpolated, `masked_partial_replicates.crossing`).
Busy uses the p95 over paired samples of max(GPU 0 time - GPU 0 deadline, GPU 1 time - GPU 1 deadline), so a share
passes only if 95% of challenges meet both deadlines together. Two deadlines, as in the peer-partial report:
D = p99 of the standalone honest runs, D_int = p99 of the honest runs interleaved with the cheats.

    python -m neumann.peer_remask_report results/peer-remask --out docs/peer-remask-report.md \
        --json results/analysis/20261205_peer-remask.json
"""

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from .masked_partial_replicates import crossing

SLACKS = (0.05, 0.5)
CASES = ("same", "different", "raw")
CASE_TEXT = dict(same="same mask on both GPUs", different="own mask per GPU, converted on every read",
                 raw="one unmasked copy, each GPU regenerates its own mask")


def p95(values):
    return float(np.percentile(values, 95))


def p99(values):
    return float(np.percentile(values, 99))


def gpu_name(result):
    name = result["env"].get("gpu") or result["env"].get("backend") or "?"
    for short in ("H100", "H200", "B200", "A100", "T4"):
        if short in str(name):
            return short
    return str(name)


def group_rows(result, path):
    groups = defaultdict(list)
    for record in result["records"]:
        key = (record["case"], record["mask_rounds"], record["regime"], record["chain_length"], record["peer_mode"])
        groups[key].append(record)
    rows = []
    for (case, rounds, regime, length, mode), records in sorted(groups.items(), key=lambda item: str(item[0])):
        honest = [r for r in records if r["method"] == "honest"]
        attacks = sorted((r for r in records if r["method"] == "peer_shared"), key=lambda r: r["peer_fraction"])
        if len(honest) != 1 or not attacks:
            continue
        busy = mode == "busy"
        base = honest[0]["samples"]
        deadlines = dict(D=(p99([s["response_ms"] for s in base]),
                            p99([s["peer_response_ms"] for s in base]) if busy else None))
        paired = [s for r in attacks for s in r["samples"]]
        deadlines["D_int"] = (p99([s["paired_honest_ms"] for s in paired]),
                              p99([s["paired_honest_peer_ms"] for s in paired]) if busy else None)
        shares = [float(r["peer_fraction"]) for r in attacks]
        points = []
        for record in attacks:
            samples = record["samples"]
            point = dict(share=float(record["peer_fraction"]), p95_ms=p95([s["response_ms"] for s in samples]),
                         median_ratio=float(np.median([s["response_ms"] for s in samples])
                                            / np.median([s["paired_honest_ms"] for s in samples])))
            if busy:
                point["peer_p95_ms"] = p95([s["peer_response_ms"] for s in samples])
            points.append(point)
        crossings = {}
        for name, (gpu0, gpu1) in deadlines.items():
            excess = [p95([max(s["response_ms"] - gpu0, s["peer_response_ms"] - gpu1) if busy
                           else s["response_ms"] - gpu0 for s in record["samples"]]) for record in attacks]
            for slack in SLACKS:
                crossings[f"{name}+{slack}"] = crossing(shares, excess, slack)
        rows.append(dict(source=str(path), source_sha256=hashlib.sha256(Path(path).read_bytes()).hexdigest(),
                         run_id=result["run_id"], gpu=gpu_name(result),
                         gpu_uuids=result["env"].get("peer", {}).get("gpu_uuids"), case=case, mask_rounds=rounds,
                         regime=regime, chain_length=length, mode=mode,
                         deadlines_ms={k: dict(gpu0=v[0], gpu1=v[1]) for k, v in deadlines.items()},
                         points=points, crossings=crossings))
    streams = {s["mask_rounds"]: s for s in result.get("mask_stream", [])}
    return rows, streams


def load(paths):
    rows, streams = [], defaultdict(list)
    files = sorted({f for p in paths for f in (Path(p).rglob("*.json") if Path(p).is_dir() else [Path(p)])})
    for path in files:
        result = json.loads(path.read_text())
        if result.get("experiment") != "peer-remask" or result.get("quick") or result.get("run_status") != "completed":
            continue
        found, stream = group_rows(result, path)
        rows += found
        for rounds, item in stream.items():
            streams[(gpu_name(result), rounds)].append(item["vs_theoretical_hbm"])
    return rows, streams


def share_text(found):
    if found["status"] == "below_grid":
        return "none"
    if found["status"] == "above_grid":
        return "whole state"
    return f"{100 * found['share']:.1f}%"


def range_text(values):
    values = sorted(values)
    return values[0] if len(set(values)) == 1 else f"{values[0]} to {values[-1]}"


def render(rows, streams):
    lines = ["# Does a per-GPU mask stop peer lending?", "",
             "Generated by `python -m neumann.peer_remask_report` from saved `neumann.peer_remask` runs; do not edit.",
             "",
             "GPU 0 keeps the first part of its state and reads the rest from GPU 1's existing full copy over NVLink, "
             "so the pair saves memory without GPU 1 storing anything extra. Cases:", ""]
    lines += [f"- **{case}**: {CASE_TEXT[case]}." for case in CASES]
    lines += ["",
              "*Idle*: GPU 1 is not challenged. *Busy*: both GPUs are challenged back to back from one host clock "
              "(alternating order, not hardware-synchronised) and both must meet their own deadline on the same "
              "challenge (the raw lender also regenerates its own mask). Hideable share = largest share of "
              "GPU 0's state that can sit on GPU 1 while p95 still meets the deadline; \"whole state\" means even 100% "
              "passed. Deadlines: D = p99 of standalone honest runs, D_int = p99 of honest runs interleaved with the "
              "cheats. Mask rounds R: more rounds make the mask slower to compute.", ""]
    for regime in sorted({r["regime"] for r in rows}):
        lines += [f"## {regime.capitalize()} regime", "",
                  "| GPU | Case | R | Lender | n | D + 0.05 ms | D_int + 0.05 ms | D + 0.5 ms | D_int + 0.5 ms | "
                  "Cheat/honest median at 100% |",
                  "|---|---|---:|---|---:|---|---|---|---|---|"]
        cells = defaultdict(list)
        for row in rows:
            if row["regime"] == regime:
                cells[(row["gpu"], CASES.index(row["case"]), row["mask_rounds"], row["mode"])].append(row)
        for (gpu, case_index, rounds, mode), group in sorted(cells.items()):
            full = [p["median_ratio"] for r in group for p in r["points"] if p["share"] == 1.0]
            ratio = range_text([f"{v:.2f}x" for v in full]) if full else "n/a"
            lines.append(f"| {gpu} | {CASES[case_index]} | {rounds} | {mode} | {len(group)} | "
                         + " | ".join(range_text([share_text(r["crossings"][key]) for r in group])
                                      for key in ("D+0.05", "D_int+0.05", "D+0.5", "D_int+0.5"))
                         + f" | {ratio} |")
        lines.append("")
    if streams:
        lines += ["## Mask speed (the honest side's cost)", "",
                  "How fast the GPU can read its whole masked state and remove the mask on the fly (`mask_stream`, "
                  "median of five), as a share of its theoretical memory bandwidth. This is what an honest workload "
                  "that actually uses the state pays; the lower it is, the more a slower mask costs honest users.",
                  "", "| GPU | R | Read + unmask vs memory bandwidth |", "|---|---:|---|"]
        for (gpu, rounds), values in sorted(streams.items()):
            lines.append(f"| {gpu} | {rounds} | {range_text([f'{100 * v:.0f}%' for v in values])} |")
        lines.append("")
    lines += ["## Caveats", "",
              "- Two-GPU containers, one-way lending, KV state only; each cheat run is paired with an honest run on "
              "the same GPU pair.",
              "- Memory saved is logical attack state only: the honest copies kept as correctness oracles are excluded.",
              "- The cheat keeps its own NVLink path warm before each timed run (`--warm self`), which favours the "
              "cheater.",
              "- Shares below the smallest tested share (1%) are interpolated between 0% and 1%.",
              "- GPU 1's mask seed is GPU 0's seed XOR a constant, so its mask is a shifted copy of GPU 0's; the "
              "cheater does not exploit this, but a deployment should use independent keys.", "",
              "## Files", ""] + [f"- [`{source}`](../{source}) (sha256 `{sha[:12]}`)" for source, sha in
                                sorted({(r["source"], r["source_sha256"]) for r in rows})] + [""]
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("paths", nargs="+")
    parser.add_argument("--out")
    parser.add_argument("--json")
    args = parser.parse_args(argv)
    rows, streams = load(args.paths)
    text = render(rows, streams)
    if args.out:
        Path(args.out).write_text(text)
    else:
        print(text)
    if args.json:
        Path(args.json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json).write_text(json.dumps(dict(rows=rows, mask_stream={f"{g}_R{r}": v for (g, r), v in
                                                                          streams.items()}), indent=1))


if __name__ == "__main__":
    main()
