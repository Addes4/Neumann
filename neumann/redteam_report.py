"""Render only saved adversarial measurements; never synthesize benchmark numbers."""

import argparse
import json
from pathlib import Path

from .bench import stats


def validate(result):
    assert result["run_status"] == "completed"
    if "config" in result:
        config = result["config"]
        state_count = len(config["states"].split(","))
        round_count = len(config["rounds"].split(","))
        chain_count = len(config["chains"].split(","))
        fraction_count = len(config["fractions"].split(","))
        honest_count = len(config.get("honest_strides", "1,4,8").split(","))
        attack_count = len(config["strides"].split(","))
        if result["env"]["backend"] == "cpu":
            honest_count = 1
            attack_count = config["strides"].split(",").count("1")
        point_count = honest_count + fraction_count * attack_count
        if config.get("controls"):
            point_count += 1
        if config.get("post_baseline"):
            point_count += 1
        assert len(result["records"]) == state_count * round_count * chain_count * point_count
    for record in result["records"]:
        assert record["y_matches_honest"]
        samples = record["samples"]
        assert len({sample["nonce"] for sample in samples}) == len(samples)
        reconstructed = stats([sample["response_ms"] for sample in samples])
        for name, value in reconstructed.items():
            assert abs(value - record["timing_ms"][name]) < 1e-9
        for sample in samples:
            if record["method"] != "honest":
                assert sample["answer"] == sample["paired_honest_answer"]
                assert sample["paired_answer_matches"]
        state = next(state for state in result["states"] if state["kind"] == record["state_kind"])
        assert record["gpu_mem_resident_bytes"] + record["gpu_mem_freed_bytes"] == state["bytes"]
        if "raw_prefix_bytes" in record:
            assert record["raw_prefix_bytes"] == round(state["bytes"] // 64 * record["honest_fraction"]) * 64
            assert record["gpu_mem_resident_bytes"] == max(record["raw_prefix_bytes"], 16) + record["compressed_suffix_bytes"]


def render(path):
    result = json.loads(path.read_text())
    validate(result)
    lines = [
        f"### `{path.name}`",
        "",
        f"Quick validation only: **{result['quick']}**. GPU: {result['env']['gpu']}.",
        f"Source: `{result['env']['git_commit']}`. UUID: `{result['env'].get('gpu_uuid')}`.",
        "",
        "Deadline D is the smallest honest p99 across layouts (p95 if fewer than 100 samples),",
        "within this file, state, mask round and chain count. All values below come from saved samples.",
        "",
        "| state | method | R | C | raw fraction | stride | freed MiB | freed % | median ms | p5 ms | p95 ms | D ms | p5 < D | p95 ≤ D | on time |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for record in result["records"]:
        if record["method"] == "honest":
            continue
        baselines = [
            baseline for baseline in result["records"]
            if baseline["method"] == "honest"
            and baseline.get("baseline_phase") != "post"
            and all(baseline[key] == record[key] for key in
                    ("state_kind", "mask_rounds", "chains", "chain_length"))
        ]
        deadline = min(
            baseline["timing_ms"]["p99"] if baseline["timing_ms"]["n"] >= 100
            else baseline["timing_ms"]["p95"]
            for baseline in baselines
        )
        timing = record["timing_ms"]
        frees_memory = record["gpu_mem_freed_bytes"] > 0
        early = "yes" if frees_memory and timing["p5"] < deadline else "no"
        reliable = "yes" if frees_memory and timing["p95"] <= deadline else "no"
        fraction = "–"
        if record["honest_fraction"] is not None:
            fraction = f"{record['honest_fraction']:.6g}"
        on_time = sum(sample["response_ms"] <= deadline for sample in record["samples"])
        lines.append(
            f"| {record['state_kind']} | {record['method']} | {record['mask_rounds']} | {record['chains']} | "
            f"{fraction} | {record['stride']} | "
            f"{record['gpu_mem_freed_bytes'] / 2**20:.4f} | "
            f"{100 * record['gpu_mem_freed_fraction']:.6f} | "
            f"{timing['median']:.6f} | {timing['p5']:.6f} | {timing['p95']:.6f} | "
            f"{deadline:.6f} | {early} | {reliable} | {on_time}/{len(record['samples'])} |"
        )
    post_baselines = [
        record for record in result["records"] if record.get("baseline_phase") == "post"
    ]
    if post_baselines:
        lines += ["", "Post-attack honest checks (diagnostic only; not used to choose D):", ""]
        for record in post_baselines:
            lines.append(
                f"- {record['state_kind']} R={record['mask_rounds']} C={record['chains']}: "
                f"median {record['timing_ms']['median']:.6f} ms, p99 {record['timing_ms']['p99']:.6f} ms."
            )
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("paths", nargs="+", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--full-only", action="store_true")
    args = parser.parse_args()
    sections = []
    for path in args.paths:
        if args.full_only and json.loads(path.read_text())["quick"]:
            continue
        sections.append(render(path))
    output = "\n".join(sections)
    if args.out:
        args.out.write_text(
            "# Saved redteam measurements\n\n"
            "Generated with `python -m neumann.redteam_report`; numbers are audited against raw samples.\n\n"
            + output
        )
    else:
        print(output)


if __name__ == "__main__":
    main()
