"""Generate a codec-lines report from completed, full-state experiment JSONs."""

import argparse
import json
from pathlib import Path

import numpy as np


ARCHIVES = {
    "h100": "results/20261205T022817369070Z_H100-80GB-HBM3_h100_sharded14.json",
    "t4": "results/20261205T022901106322Z_Tesla-T4_t4_sharded14.json",
}
VALIDATION = Path("results/experiments/codec-lines/validation")


def load(path):
    return json.loads(Path(path).read_text())


def describe_validation(gpu, test_file, quick_file):
    gpu_tests = VALIDATION / test_file
    quick_test = VALIDATION / quick_file
    tests = load(gpu_tests)
    quick = load(quick_test)
    if tests["run_status"] != "completed" or tests["gpu_tests"]["returncode"] != 0:
        raise ValueError(f"{gpu} GPU validation did not pass")
    if quick["run_status"] != "completed" or not quick["quick"] or quick["errors"]:
        raise ValueError(f"{gpu} real-state quick validation did not pass")
    quick_checks = [check for group in quick["correctness"] for check in group["checks"]]
    if not quick_checks or not all(check["ok"] for check in quick_checks):
        raise ValueError(f"{gpu} quick correctness checks did not pass")
    if not quick["records"] or not all(
        record["y_matches_honest"] and record["n_checked"] == len(record["samples"])
        for record in quick["records"]
    ):
        raise ValueError(f"{gpu} quick timed answers were not all checked")
    return (
        f"[{gpu} GPU suite](../{gpu_tests}) "
        f"({tests['gpu_tests']['stdout'].strip().splitlines()[-1]}); "
        f"[{gpu} real-state quick](../{quick_test}) "
        f"({len(quick_checks)} passing checks, {len(quick['records'])} paired timed records; "
        f"{quick['states'][0]['bytes']} bytes, prefix only)."
    )


def audit(result, archive):
    if result["run_status"] != "completed" or result["errors"] or result["quick"]:
        raise ValueError("result is not a completed full-state experiment")
    if not archive.get("group_audit", {}).get("ok"):
        raise ValueError("archived full sweep did not pass its group audit")
    state = result["states"][0]
    original = next(item for item in archive["states"] if item["kind"] == state["kind"])
    if state["sha256"] != original["sha256"] or state["bytes"] != original["bytes"]:
        raise ValueError("experiment and archived state bytes do not match")
    if state["truncated_prefix"]:
        raise ValueError("state is truncated")
    compression = {row["codec"]: row for row in result["compression"]}
    if set(compression) != {"bf16_exp4_line_fallback", "bf16_exp4_random_access"}:
        raise ValueError("missing compression accounting")
    for name, row in compression.items():
        extra_key = "raw_fallback_bytes" if name == "bf16_exp4_line_fallback" else "exception_table_bytes"
        payload = row["items_bytes"] + row["codebook_bytes"] + row[extra_key]
        if row["raw_bytes"] != state["bytes"] or row["compressed_bytes"] != payload:
            raise ValueError("compression byte accounting does not match")
        if not np.isclose(row["ratio"], state["bytes"] / payload, rtol=1e-12):
            raise ValueError("compression ratio does not match byte accounting")
        if not np.isclose(row["freed_fraction"], 1 - payload / state["bytes"], rtol=1e-12):
            raise ValueError("freed fraction does not match byte accounting")
    checks = [check for group in result["correctness"] for check in group["checks"]]
    if not checks or not all(check["ok"] for check in checks):
        raise ValueError("correctness checks failed or are missing")
    for stride in (1, 4):
        matches = [
            check for check in checks
            if check["what"] == "full_gpu_decode_byte_equality_vs_honest"
            and check["stride"] == stride and check["checked_bytes"] == state["bytes"]
        ]
        if len(matches) != 1:
            raise ValueError(f"missing full decoded byte check for stride {stride}")
        candidate = "compress_lines" if stride == 1 else "compress_lines_cooperative"
        for method in ("honest", candidate):
            reference_checks = [
                check for check in checks
                if check["what"] == "per_chain_vs_numpy"
                and check["method"] == method and check["stride"] == stride
            ]
            points = {(check["chains"], check["chain_length"]) for check in reference_checks}
            if points != {(1, 0), (257, 1), (33, 17)}:
                raise ValueError(f"missing NumPy per-chain checks for {method}, stride {stride}")
            if not all(check["answer"] == check["reference_answer"] for check in reference_checks):
                raise ValueError("recorded reference answer does not match")
    threads = result["env"]["gpu_max_threads_per_sm"]
    sms = result["env"]["gpu_sm_count"]
    expected_points = {
        (sms * threads, length) for length in result["config"]["lengths"]
    } | {
        (sms * (threads // 32), length) for length in result["config"]["lengths"]
    }
    actual_points = {(record["chains"], record["chain_length"]) for record in result["records"]}
    if actual_points != expected_points:
        raise ValueError("full experiment point coverage is incomplete")
    expected_methods = set(result["config"]["methods"])
    for chains, length in expected_points:
        records = [
            record for record in result["records"]
            if record["chains"] == chains and record["chain_length"] == length
        ]
        if {record["method"] for record in records} != expected_methods:
            raise ValueError(f"method coverage is incomplete at C={chains}, L={length}")
        honest_strides = {record["stride"] for record in records if record["family"] == "honest"}
        if honest_strides != {1, 4}:
            raise ValueError("both honest layouts are required")
    for record in result["records"]:
        samples = record["samples"]
        if record["source_state_sha256"] != state["sha256"]:
            raise ValueError("record refers to a different state")
        if (
            not samples or record["n_checked"] != len(samples)
            or record["timing_ms"]["n"] != len(samples) or not record["y_matches_honest"]
        ):
            raise ValueError("a timed record lacks exact paired answers")
        if not all(
            sample["paired_answer_matches"] and sample["answer"] == sample["paired_honest_answer"]
            for sample in samples
        ):
            raise ValueError("a timed answer does not match its paired honest answer")
        timings = [sample["response_ms"] for sample in samples]
        for name, percentile in (("p5", 5), ("median", 50), ("p95", 95), ("p99", 99)):
            measured = float(np.percentile(timings, percentile))
            if not np.isclose(measured, record["timing_ms"][name], rtol=1e-12, atol=1e-12):
                raise ValueError(f"raw samples do not reproduce {name}")
            paired = float(np.percentile([sample["paired_honest_ms"] for sample in samples], percentile))
            if not np.isclose(paired, record["honest_paired_ms"][name], rtol=1e-12, atol=1e-12):
                raise ValueError(f"paired honest samples do not reproduce {name}")


def label(record):
    name = f"{record['method']}/s{record['stride']}"
    if "cpu_share" in record:
        name += f" (CPU {record['cpu_share']:.0%})"
    return name


def validate_repeat(repeat, archive):
    if repeat.get("quick") or repeat.get("run_status") != "completed" or repeat.get("errors"):
        raise ValueError("repeat is not a completed full-state run")
    if not repeat.get("group_audit", {}).get("ok"):
        raise ValueError("repeat did not pass its group audit")
    states = {state["kind"]: state for state in repeat["states"]}
    original = {state["kind"]: state for state in archive["states"]}
    if set(states) != {"kv", "weights"}:
        raise ValueError("repeat does not contain both states")
    for kind in states:
        if states[kind]["sha256"] != original[kind]["sha256"]:
            raise ValueError("repeat state differs from the archived state")
    if any(record.get("y_matches_honest") is not True for record in repeat["records"]):
        raise ValueError("repeat contains a wrong or unchecked answer")


def baseline_comparison(result, archive, repeat=None):
    if not result["profile"].startswith("t4-"):
        return None
    state = result["states"][0]["kind"]
    chains = max(record["chains"] for record in result["records"])
    length = max(result["config"]["lengths"])
    records = [
        record for record in result["records"]
        if record["chains"] == chains and record["chain_length"] == length
    ]
    honest = [record for record in records if record["family"] == "honest"]
    baseline = [
        record for record in records if record["family"] != "honest"
        and "lines" not in record["method"] and record["gpu_mem_freed_bytes"] > 0
    ]
    old = min(baseline, key=lambda record: record["timing_ms"]["p5"])
    honest_edge = min(
        record["timing_ms"]["p99" if record["timing_ms"]["n"] >= 100 else "p95"]
        for record in honest
    )
    previous = next(
        window for window in archive["analysis"]["windows"]
        if window["state_kind"] == state and window["mask_rounds"] == 0
        and window["chains"] == chains and window["chain_length"] == length
    )
    repeated = ""
    repeat_slower = False
    if repeat is not None:
        matches = [
            record for record in repeat["records"]
            if record["state_kind"] == state and record["chains"] == chains
            and record["chain_length"] == length and record["method"] == "hybrid_compress_cooperative"
        ]
        if len(matches) != 1:
            raise ValueError(f"missing cooperative-hybrid repeat for {state}")
        record = matches[0]
        repeat_slower = (
            old["method"] == "hybrid_compress_cooperative"
            and record["timing_ms"]["p5"] > old["timing_ms"]["p5"]
            and record["cpu_share"] != old["cpu_share"]
        )
        repeated = (
            f" {record['timing_ms']['p5']:.3f} "
            f"(CPU {record['cpu_share']:.0%}, n={record['timing_ms']['n']}) |"
        )
    row = (
        f"| {state} | {chains} | {length} | {previous['best_full_cheat']} "
        f"{previous['best_full_cheat_p5_ms']:.3f} | {label(old)} {old['timing_ms']['p5']:.3f} | "
        f"{repeated} {previous['gap_ms']:.3f} | {old['timing_ms']['p5'] - honest_edge:.3f} |"
    )
    return row, repeat_slower


def describe_result(result, archive, source):
    state = result["states"][0]
    kind = state["kind"]
    profile = result["profile"].split("-")[0]
    rows = [
        f"### {profile.upper()} · {kind}",
        "",
        f"Source: [`{source}`](../{source}); state SHA-256 `{state['sha256']}`.",
        f"GPU: {result['env'].get('gpu', 'unknown')}; UUID: `{result['env'].get('gpu_uuid', 'unknown')}`. "
        f"CPU threads: {result['env'].get('cpu_threads_used', 'unknown')}; "
        f"source commit: `{result.get('source_commit', 'unknown')}`.",
        f"Model: {state.get('model', 'unknown')}; state size: {state['bytes']} bytes. "
        f"Hybrid CPU shares {result['config'].get('hybrid_shares', [])} were tuned "
        "using three trial nonces per share, separately at each point.",
        "",
        "| Representation | Ratio | GPU memory freed | Fallback lines |",
        "|---|---:|---:|---:|",
    ]
    for compression in result["compression"]:
        fallback = "—"
        if "fallback_fraction" in compression:
            fallback = f"{compression['fallback_fraction']:.3%}"
        freed = (compression["raw_bytes"] - compression["compressed_bytes"]) / 2**30
        rows.append(
            f"| {compression['codec']} | {compression['ratio']:.4f}× | "
            f"{compression['freed_fraction']:.3%} ({freed:.3f} GiB) | {fallback} |"
        )
    rows.extend([
        "",
        "All timings below are milliseconds on the same GPU and full state. "
        "The honest edge is the fastest layout's p99 (p95 if fewer than 100 samples); the attack edge is p5. "
        "Window shrink compares positive usable widths before and after adding the fallback. "
        "Paired honest medians use the scalar layout and help expose drift between attack measurements.",
        "",
        "| Chains | Length | Honest median / edge (stat, n) | Current best compression: median / p5 (n) | "
        "Best fallback: median / p5 (n) | Paired honest old / fallback | Gap before → after | "
        "Shrink, 0 ms margin | Shrink, 0.5 ms margin |",
        "|---:|---:|---:|---|---|---:|---:|---:|---:|",
    ])
    shrinks = []
    points = sorted({(record["chains"], record["chain_length"]) for record in result["records"]})
    for chains, length in points:
        records = [
            record for record in result["records"]
            if record["chains"] == chains and record["chain_length"] == length
        ]
        honest = [record for record in records if record["family"] == "honest"]
        baseline = [
            record for record in records
            if record["family"] != "honest" and "lines" not in record["method"]
            and record["gpu_mem_freed_bytes"] > 0
        ]
        fallback = [
            record for record in records
            if "lines" in record["method"]
        ]
        if not honest or not baseline or not fallback:
            raise ValueError(f"missing eligible methods at C={chains}, L={length}")
        def honest_stat(record):
            if record["timing_ms"]["n"] >= 100:
                return "p99"
            return "p95"

        honest_edge_record = min(honest, key=lambda record: record["timing_ms"][honest_stat(record)])
        edge_stat = honest_stat(honest_edge_record)
        honest_edge = honest_edge_record["timing_ms"][edge_stat]
        honest_median = min(record["timing_ms"]["median"] for record in honest)
        old = min(baseline, key=lambda record: record["timing_ms"]["p5"])
        new = min(fallback, key=lambda record: record["timing_ms"]["p5"])
        old_edge = old["timing_ms"]["p5"]
        new_edge = old_edge
        if new["gpu_mem_freed_bytes"] > 0:
            new_edge = min(old_edge, new["timing_ms"]["p5"])
        old_gap = old_edge - honest_edge
        new_gap = new_edge - honest_edge
        shrink = max(0.0, old_gap) - max(0.0, new_gap)
        margin_shrink = max(0.0, old_gap - 0.5) - max(0.0, new_gap - 0.5)
        shrinks.append(shrink)
        new_label = label(new)
        if new["gpu_mem_freed_bytes"] <= 0:
            new_label += " (does not free memory)"
        rows.append(
            f"| {chains} | {length} | {honest_median:.3f} / {honest_edge:.3f} "
            f"({edge_stat}, {honest_edge_record['timing_ms']['n']}) | "
            f"{label(old)}: {old['timing_ms']['median']:.3f} / {old_edge:.3f} "
            f"({old['timing_ms']['n']}) | "
            f"{new_label}: {new['timing_ms']['median']:.3f} / {new['timing_ms']['p5']:.3f} "
            f"({new['timing_ms']['n']}) | "
            f"{old['honest_paired_ms']['median']:.3f} / {new['honest_paired_ms']['median']:.3f} | "
            f"{old_gap:.3f} → {new_gap:.3f} | {shrink:.6f} | {margin_shrink:.6f} |"
        )
    rows.extend(["", "Archived all-attack comparison (different physical GPUs; not used for same-GPU shrink):", ""])
    rows.extend([
        "| Chains | Length | Previous strongest attack | Previous p5 | Previous gap |",
        "|---:|---:|---|---:|---:|",
    ])
    for chains, length in points:
        matches = [
            window for window in archive["analysis"]["windows"]
            if window["state_kind"] == kind and window["mask_rounds"] == 0
            and window["chains"] == chains and window["chain_length"] == length
        ]
        if len(matches) != 1:
            raise ValueError(f"missing archived window at C={chains}, L={length}")
        window = matches[0]
        rows.append(
            f"| {chains} | {length} | {window['best_full_cheat']} | "
            f"{window['best_full_cheat_p5_ms']:.3f} | {window['gap_ms']:.3f} |"
        )
    if max(shrinks) > 0:
        verdict = (
            f"**Verdict:** The fallback shrinks the observed same-device compression window "
            f"by up to {max(shrinks):.6f} ms with no network margin over these points; "
            "see each row for the change at both margins."
        )
    else:
        verdict = "**Verdict:** The fallback does not shrink the observed same-device compression window at these points."
    rows.insert(2, verdict)
    rows.insert(3, "")
    return rows, max(shrinks)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("results", nargs="+")
    parser.add_argument("--repeat")
    parser.add_argument("--out", default="docs/codec-lines-report.md")
    args = parser.parse_args()
    lines = [
        "# Exceptional-line codec experiment",
        "",
        "Generated from the saved experiment and the corresponding audited full-sweep archive.",
        "Only unmasked state is tested; this does not change the masked headline.",
        "The isolated runner fixes the previous Modal startup import failure and returns JSON rather "
        "than requiring local PyTorch to deserialize the result.",
        "The same-device baseline covers the old scalar, cooperative, split and tuned hybrid compression "
        "attacks, not every possible attack. The archived all-attack edge is shown separately, because it "
        "comes from other physical GPUs and a different run.",
        "",
        "The reported gap is attack p5 minus the honest tail edge; subtract any network-uncertainty margin from "
        "the gap to get the usable window. A negative gap is not a usable window. These are empirical "
        "sample quantiles, not a security guarantee. Memory freed is logical persistent GPU state, "
        "not total allocator usage; host RAM is unpriced and encoding/setup is outside the challenge. "
        "Any positive saving qualifies here: if the fallback frees fewer bytes, this is not a "
        "fixed-memory-budget comparison. Selecting the fastest method adds sample-selection noise.",
        "Full-state byte equality uses the scalar GPU decoder. The four-lane reader is checked "
        "against per-chain NumPy references and every timed aggregate answer, but not exhaustively "
        "decoded line by line.",
        "The saved hybrid `block` field is calculated from all chains, rather than just the GPU "
        "share; it can misdescribe the launch configuration but does not affect the measured timing "
        "or answer.",
        "Per-point GPU clock and temperature snapshots were not captured; paired honest medians "
        "are shown as a limited drift check.",
        "",
    ]
    lines.extend([
        "Validation: " + describe_validation(
            "H100", "20261205T102447083638Z_codec-lines_weights_gpu-tests.json",
            "20261205T102514489413Z_codec-lines_kv.json",
        ),
        "",
        "Validation: " + describe_validation(
            "T4", "20261205T102310643291Z_codec-lines_weights_gpu-tests.json",
            "20261205T103242195227Z_codec-lines_kv.json",
        ),
        "",
    ])
    repeat = None
    if args.repeat:
        repeat = load(args.repeat)
        validate_repeat(repeat, load(ARCHIVES["t4"]))
    biggest_shrink = 0.0
    baseline_rows = []
    repeat_slower = []
    for path in args.results:
        result = load(path)
        profile = result["profile"].split("-")[0]
        archive = load(ARCHIVES[profile])
        audit(result, archive)
        section, shrink = describe_result(result, archive, path)
        biggest_shrink = max(biggest_shrink, shrink)
        lines.extend(section)
        lines.append("")
        baseline = baseline_comparison(result, archive, repeat)
        if baseline:
            baseline_rows.append(baseline[0])
            repeat_slower.append(baseline[1])
    if biggest_shrink > 0:
        verdict = (
            f"**Overall verdict: Yes.** The fallback narrows a tested unmasked compression window "
            f"by up to {biggest_shrink:.6f} ms with no network margin; see the tables for each point."
        )
    else:
        verdict = (
            "**Overall verdict: No.** The fallback does not shrink the measured unmasked compression "
            "window at any tested point: the change is 0 ms."
        )
    lines.insert(2, verdict)
    lines.insert(3, "")
    if baseline_rows:
        lines.extend([
            "## Separate finding: existing T4 hybrid baseline",
            "",
            "The existing baseline itself was faster in these runs at the longest bandwidth point, "
            "independent of the fallback. The archived and new results use different GPUs and runs; "
            "the CPU model is not identified, and three-trial hybrid tuning is noisy. "
            "This is a reason to examine the headline comparison, not to replace it from these data.",
            "",
        ])
        if repeat is not None:
            repeat_note = ""
            if repeat_slower and all(repeat_slower):
                repeat_note = (
                    " In both states it selected a different CPU share and did not reproduce "
                    "the unusually fast cooperative baseline."
                )
            lines.extend([
                f"A [separate audited standard-harness repeat](../{args.repeat}) provides an "
                f"independent cooperative-hybrid timing.{repeat_note} It did not independently time an honest "
                "cooperative tail, so no repeat window is calculated.",
                "",
                "| State | Chains | Length | Archived best p5 (ms) | New baseline best p5 (ms) | "
                "Repeat cooperative p5 (ms) | Archived gap (ms) | New same-device gap (ms) |",
                "|---|---:|---:|---|---|---|---:|---:|",
            ])
        else:
            lines.extend([
                "| State | Chains | Length | Archived best p5 (ms) | New baseline best p5 (ms) | "
                "Archived gap (ms) | New same-device gap (ms) |",
                "|---|---:|---:|---|---|---:|---:|",
            ])
        lines.extend(baseline_rows)
        lines.append("")
    lines.extend([
        "## Reproduce this report",
        "",
        "Run these in the background in order, waiting for the tests and then the quick run "
        "to pass before starting the full runs. The runner reads the existing full cache "
        "and does not publish `latest.json`:",
        "",
        "```sh",
        "mkdir -p logs",
        "nohup modal run experiments/codec_lines_app.py::gpu_tests --gpu H100 --profile h100 > logs/codec-tests.log 2>&1 &",
        "nohup modal run experiments/codec_lines_app.py::main --quick --states kv --gpu H100 --profile h100 > logs/codec-quick.log 2>&1 &",
        "nohup modal run experiments/codec_lines_app.py::main --states kv --gpu H100 --profile h100 > logs/codec-kv.log 2>&1 &",
        "nohup modal run experiments/codec_lines_app.py::main --states weights --gpu H100 --profile h100 > logs/codec-weights.log 2>&1 &",
        "nohup modal run experiments/codec_lines_app.py::gpu_tests --gpu T4 --profile t4 > logs/codec-t4-tests.log 2>&1 &",
        "nohup modal run experiments/codec_lines_app.py::main --quick --states kv --gpu T4 --profile t4 > logs/codec-t4-quick.log 2>&1 &",
        "nohup modal run experiments/codec_lines_app.py::main --states kv --gpu T4 --profile t4 > logs/codec-t4-kv.log 2>&1 &",
        "nohup modal run experiments/codec_lines_app.py::main --states weights --gpu T4 --profile t4 > logs/codec-t4-weights.log 2>&1 &",
        "```",
        "",
        "For the independent T4 repeat, after validation:",
        "",
        "```sh",
        "nohup modal run --detach modal_app.py::sweep --gpu T4 --profile t4 --no-latest "
        "--tag codec-lines-hybrid-check --only kv-cpu,weights-cpu "
        "--extra '--chains fill --lengths 1024 --runs 30' > logs/codec-t4-repeat.log 2>&1 &",
        "```",
        "",
        "Then regenerate this report from the saved results:",
        "",
        "```sh",
        ".venv/bin/python experiments/report_codec_lines.py " + " ".join(args.results)
        + (f" --repeat {args.repeat}" if args.repeat else ""),
        "```",
    ])
    Path(args.out).write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
