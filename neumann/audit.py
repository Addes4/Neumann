"""Check saved shard coverage and correctness without trusting an empty errors list.

    python -m neumann.audit results/shards/<group>/*.json
"""

import argparse
import json
from pathlib import Path


def record_key(record):
    return (
        record["method"], record.get("state_kind"), record.get("chains"),
        record.get("chain_length"), record.get("stride"), record.get("honest_fraction"),
        record.get("host_fraction"), record.get("mask_rounds") or 0,
    )


def expected_keys(result):
    config = result["config"]
    env = result["env"]
    gpu = env["backend"] == "gpu"
    fill = env.get("gpu_sm_count", 1) * env.get("gpu_max_threads_per_sm", 256)
    chain_counts = []
    for value in config["chains"]:
        if str(value) == "fill":
            chain_counts.append(fill)
        elif str(value) == "warps":
            chain_counts.append(fill // 32)
        else:
            chain_counts.append(int(value))
    expected = set()

    def add(method, kind, chains=None, length=None, stride=1, fraction=None, host=None, rounds=0):
        expected.add((method, kind, chains, length, stride, fraction, host, rounds))

    def strides(chains, cooperative=False):
        layouts = [1]
        if gpu and config["item_bytes"] == 64 and cooperative:
            layouts.append(4)
        if gpu and chains * 32 <= fill:
            layouts.append(32)
        return layouts

    phases = set(result.get("phases", []))
    for state in result["states"]:
        kind = state["kind"]
        for chains in chain_counts:
            if "calib" in phases and gpu:
                for length in config["lengths"]:
                    if length > 0:
                        add("gather_ceiling", kind, chains, length)
            if "sweep" in phases:
                for method in config["methods"]:
                    for length in config["lengths"]:
                        if method == "offload_naive" and length > config["naive_max_length"]:
                            continue
                        if method.startswith("hybrid_") and length == 0:
                            continue
                        layouts = [1]
                        if gpu and config["item_bytes"] == 64:
                            if method in ("honest", "offload_zerocopy"):
                                layouts.append(4)
                            elif method == "hybrid_offload_zerocopy":
                                layouts = [4]
                            elif method in ("compress_cooperative", "hybrid_compress_cooperative"):
                                layouts = [4]
                        for stride in layouts:
                            add(method, kind, chains, length, stride)
            if "partial" in phases:
                for stride in strides(chains, cooperative=True):
                    add("honest", kind, chains, config["partial_length"], stride)
                for method in ("partial_offload", "partial_compress", "partial_comp_offload"):
                    if method == "partial_comp_offload":
                        fractions = config["comp_offload_fractions"]
                    else:
                        fractions = config["fractions"]
                    for fraction in fractions:
                        for stride in strides(chains, cooperative=method == "partial_offload"):
                            if method == "partial_comp_offload":
                                add(method, kind, chains, config["partial_length"], stride, 0.0, fraction)
                            else:
                                add(method, kind, chains, config["partial_length"], stride, fraction)
            if "mask" in phases:
                for rounds in config["mask_rounds"]:
                    for method in ("honest", "mask_regen_perread"):
                        add(method, kind, chains, config["partial_length"], rounds=rounds)
                    if gpu and config["item_bytes"] == 64 and config.get("cooperative_decode"):
                        for method in ("honest", "mask_regen_cooperative"):
                            add(method, kind, chains, config["partial_length"], stride=4, rounds=rounds)
        if "mask" in phases:
            for rounds in config["mask_rounds"]:
                if gpu:
                    add("mask_throughput", kind, stride=None, rounds=rounds)
                    add("mask_regen_bulk", kind, chain_counts[0], config["partial_length"], rounds=rounds)
        if "recompute" in phases and kind == "kv":
            add("recompute", kind, chain_counts[0], config["partial_length"])
    return expected


def audit(result):
    expected = expected_keys(result)
    actual = {record_key(record) for record in result["records"]}
    failed_checks = [
        check for group in result.get("correctness", [])
        for check in group["checks"] if not check["ok"]
    ]
    wrong_answers = [record_key(record) for record in result["records"]
                     if record.get("y_matches_honest") is False]
    missing = sorted(expected - actual, key=str)
    unfinished = result.get("run_status") not in (None, "completed")
    return {
        "run_id": result["run_id"],
        "shard": result.get("shard"),
        "run_status": result.get("run_status", "unknown (legacy result)"),
        "records": len(result["records"]),
        "missing": missing,
        "unexpected": sorted(actual - expected, key=str),
        "errors": result.get("errors", []),
        "skipped": result.get("skipped", []),
        "failed_checks": failed_checks,
        "wrong_answers": wrong_answers,
        "honest_drift": result.get("analysis", {}).get("honest_drift"),
        "ok": bool(result["states"]) and not (
            missing or failed_checks or wrong_answers or result.get("errors") or unfinished
        ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs="+", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    reports = [audit(json.loads(path.read_text())) for path in args.paths]
    text = json.dumps(reports, indent=2)
    if args.out:
        args.out.write_text(text + "\n")
    print(text)
    if not all(report["ok"] for report in reports):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
