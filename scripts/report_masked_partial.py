"""Audit targeted raw samples and produce the separate small-share report."""

import argparse
import copy
import hashlib
import json
import shlex
from collections import defaultdict
from pathlib import Path

import numpy as np

from neumann.bench import stats
from neumann import report as standard_report


def deadline_baseline(records):
    candidates = []
    for record in records:
        is_control = (record["method"] == "partial_offload"
                      and record.get("host_fraction") == 0
                      and record.get("gpu_mem_freed_bytes") == 0)
        if record["method"] == "honest" or is_control:
            assert record["timing_ms"]["n"] >= 100
            candidates.append(record)
    return min(candidates, key=lambda record: record["timing_ms"]["p99"])


def share_boundaries(records, deadline):
    """Keep failed smaller shares visible instead of forcing a monotone cutoff."""
    best_by_share = {}
    for record in records:
        if record["method"] == "honest":
            continue
        share = record["host_fraction"]
        previous = best_by_share.get(share)
        if previous is None or record["timing_ms"]["p95"] < previous["timing_ms"]["p95"]:
            best_by_share[share] = record
    passing = []
    failing = []
    for share, record in sorted(best_by_share.items()):
        if share == 0:
            continue
        if record["timing_ms"]["p95"] <= deadline:
            passing.append(share)
        else:
            failing.append(share)
    largest_pass = max(passing, default=None)
    first_fail = min(failing, default=None)
    next_fail = None
    if largest_pass is not None:
        larger_failures = [share for share in failing if share > largest_pass]
        next_fail = min(larger_failures, default=None)
    control = best_by_share.get(0)
    control_passes = control is not None and control["timing_ms"]["p95"] <= deadline
    nonmonotone = largest_pass is not None and first_fail is not None and first_fail < largest_pass
    pass_margin = None
    if largest_pass is not None:
        pass_margin = deadline - best_by_share[largest_pass]["timing_ms"]["p95"]
    return dict(largest_pass=largest_pass, first_fail=first_fail, next_fail=next_fail,
                control_passes=control_passes, nonmonotone=nonmonotone, pass_margin_ms=pass_margin)


def format_share(share):
    if share is None:
        return "none"
    return f"{100 * share:g}%"


def boundary_rows(records, state, rounds, regime):
    deadline = deadline_baseline(records)["timing_ms"]["p99"]
    rows = []
    for slack in (0, 0.05, 0.5):
        boundary = share_boundaries(records, deadline + slack)
        largest = format_share(boundary["largest_pass"])
        first_fail = format_share(boundary["first_fail"])
        next_fail = format_share(boundary["next_fail"])
        if boundary["largest_pass"] is None:
            if boundary["control_passes"]:
                largest = "0% (control only)"
                status = "control passes; first positive share fails"
                next_fail = first_fail
            else:
                status = "no passing endpoint; zero-share control also misses"
                next_fail = "not bracketed"
        elif boundary["next_fail"] is None:
            status = "upper boundary not reached"
        else:
            status = "bracketed on tested grid"
        if boundary["nonmonotone"]:
            status += "; non-monotonic earlier failure"
        if boundary["pass_margin_ms"] is not None:
            status += f"; pass margin {boundary['pass_margin_ms']:.6f} ms"
        rows.append(f"| {state} | {rounds} | {regime} | D+{slack:g} ms | {deadline + slack:.6f} "
                    f"| {largest} | {first_fail} | {next_fail} | {status} |")
    return rows


def bundle_results(paths, output):
    """Keep raw shard files immutable and expose one conventional result JSON."""
    results = [json.loads(path.read_text()) for path in paths]
    for result in results:
        audit_result(result)
    first = results[0]
    for result in results[1:]:
        for key in ("profile", "quick", "config"):
            assert result[key] == first[key], f"incompatible {key}"
        assert result["env"]["gpu"] == first["env"]["gpu"]
    bundle = copy.deepcopy(first)
    bundle["run_id"] = output.stem
    bundle["source_files"] = [str(path) for path in paths]
    bundle["source_sha256"] = {str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in paths}
    bundle["env"]["shards"] = [
        dict(shard=result["run_id"], gpu_uuid=result["env"].get("gpu_uuid"),
             git_commit=result["env"].get("git_commit")) for result in results]
    bundle["sharded"] = dict(n=len(results), same_gpu_model=True, analysis_compatible=True,
                             note="One GPU per state. All baselines and attacks for a state use that same GPU.")
    for key in ("records", "correctness", "states", "compression", "errors", "skipped"):
        bundle[key] = []
        for result in results:
            for entry in result[key]:
                bundle[key].append(dict(entry, shard=result["run_id"]))
    bundle["requested_states"] = [state["kind"] for state in bundle["states"]]
    assert len(set(bundle["requested_states"])) == len(bundle["requested_states"]), "duplicate states"
    standard_report.annotate(bundle)
    audit_result(bundle)
    bundle["publication_eligible"] = False
    bundle["targeted_audit"] = dict(ok=True, scope="complete requested masked-partial grid, not a full sweep")
    output.write_text(json.dumps(bundle, indent=1) + "\n")
    return output


def audit_result(result):
    assert result["run_status"] == "completed", result["run_status"]
    assert not result["errors"], result["errors"]
    assert result["records"]
    for correctness in result["correctness"]:
        assert all(check["ok"] for check in correctness["checks"])
    seen = set()
    for record in result["records"]:
        assert record["y_matches_honest"]
        samples = record["samples"]
        assert len(samples) == record["timing_ms"]["n"]
        measured = stats([sample["response_ms"] for sample in samples])
        for key in measured:
            assert np.isclose(measured[key], record["timing_ms"][key]), key
        if record["method"] != "honest":
            assert record["n_checked"] == len(samples)
            paired = stats([sample["paired_honest_ms"] for sample in samples])
            differences = stats([sample["paired_difference_ms"] for sample in samples])
            for key in paired:
                assert np.isclose(paired[key], record["honest_paired_ms"][key])
                assert np.isclose(differences[key], record["extra_ms_paired"][key])
            for sample in samples:
                assert sample["paired_answer_matches"]
                assert sample["answer"] == sample["paired_honest_answer"]
                assert sample["paired_honest_ms"] is not None
                assert np.isclose(sample["paired_difference_ms"],
                                  sample["response_ms"] - sample["paired_honest_ms"])
        for sample in samples:
            assert sample["nonce"] not in seen, "reused timed nonce"
            seen.add(sample["nonce"])
    for state in result["states"]:
        state_records = [record for record in result["records"] if record["state_kind"] == state["kind"]]
        assert all(record["source_state_sha256"] == state["sha256"] for record in state_records)
        shard_uuids = {shard["shard"]: shard["gpu_uuid"] for shard in result["env"].get("shards", [])}
        for record in state_records:
            expected_uuid = shard_uuids.get(record.get("shard"), result["env"].get("gpu_uuid"))
            assert record["gpu_uuid"] == expected_uuid
        chains_list = sorted({record["chains"] for record in state_records})
        assert len(chains_list) == len(result["config"]["chains"])
        for rounds in result["config"]["mask_rounds"]:
            for chains in chains_list:
                point = [record for record in state_records
                         if record["mask_rounds"] == rounds and record["chains"] == chains]
                expected_layouts = {1}
                if result["env"]["backend"] == "gpu":
                    expected_layouts.add(4)
                    if point[0]["regime"] == "latency":
                        expected_layouts.add(32)
                if result["config"].get("layouts"):
                    expected_layouts = set(result["config"]["layouts"])
                assert {record["stride"] for record in point
                        if record["method"] == "honest"} == expected_layouts
                for share in result["config"]["host_fractions"]:
                    attacks = [record for record in point if record["method"] == "partial_offload"
                               and record["host_fraction"] == share]
                    assert {record["stride"] for record in attacks} == expected_layouts
                    for record in attacks:
                        assert abs(record["gpu_mem_freed_fraction"] - share) <= 1 / state["n_items"]


def build_report(paths, limits=None, replicates=None):
    results = [json.loads(path.read_text()) for path in paths]
    run_labels = {result["run_id"]: f"run {index + 1}" for index, result in enumerate(results)}
    for result in results:
        audit_result(result)
    repeat_description = "One run is shown; all comparisons use its own same-GPU baselines."
    if len(results) > 1:
        repeat_description = (
            "Runs are reported separately: each uses its own same-GPU baselines. Run 2 checks "
            "the zero-share control and the two key positive shares with more samples; it is not "
            "pooled with the first run or selected as a replacement for less favourable measurements. "
            "Run 3, when present, extends the grid above the original endpoint without pooling runs.")
    lines = ["# Masked partial offload at small shares", ""]
    if replicates is not None:
        from neumann.masked_partial_replicates import render

        lines += [
            "**Read this first.** The earlier runs below measured KV and weights on different single GPUs, so their "
            "crossings mix up the state with the machine. An independent review found that the host-path speed, "
            "and with it the crossing, differs between H100 machines, and that a burst of host-side interference "
            "inflated the KV R=0 rows of the dense bandwidth run. The section below supersedes the single-GPU "
            "estimates: it measures the same grid on separate GPUs, with KV and weights on one GPU each, shuffled "
            "share order, and no smoothing. In the older sections, the D+0 rows carry no information, because the "
            "zero-share control already misses that deadline in several cases.", "",
            f"Generated analysis: `{replicates['_artifact_path']}` (SHA-256 `{replicates['_artifact_sha256']}`).", ""]
        lines += ["#" + line if line.startswith("#") else line for line in render(replicates)]
        lines += [f"Regenerate it with `python -m neumann.masked_partial_replicates "
                  f"results/masked-partial-replicates/*/*/*.json --out {replicates['_artifact_path']}`.", "",
                  "# Earlier single-GPU runs", ""]
    lines += ["Result files:"]
    for path, result in zip(paths, results, strict=True):
        lines.append(f"- **{run_labels[result['run_id']]}:** `{path}` "
                     f"(SHA-256 `{hashlib.sha256(path.read_bytes()).hexdigest()}`)")
        for source_path, checksum in result.get("source_sha256", {}).items():
            lines.append(f"  - Immutable source `{source_path}` (SHA-256 `{checksum}`)")
    if limits is not None:
        from neumann.masked_partial_limit import render_limits

        report_paths = {str(path) for path in paths}
        limit_sources = dict(limits["source_sha256"])
        limit_sources.update(limits.get("reference_sha256", {}))
        for source_path, checksum in limit_sources.items():
            assert source_path in report_paths, "limit analysis must use a displayed source run"
            assert hashlib.sha256(Path(source_path).read_bytes()).hexdigest() == checksum
        lines += ["", *render_limits(limits)]
    reproduce = ["python", "-m", "scripts.report_masked_partial", *map(str, paths)]
    if limits is not None:
        reproduce += ["--limits", limits.get("_artifact_path", "<generated analysis JSON>")]
    reproduce += ["--out", "docs/masked-partial-report.md"]
    lines += [
        "", "## Method and interpretation", "",
        "Targeted H100 measurements, not a full sweep. Native cached Qwen state is split at a line "
        "boundary: the prefix remains on GPU and the tail is in mapped pinned host RAM. For R > 0, "
        "**both portions hold already-masked bytes**: masking is setup work, not challenge-time work. "
        "R=0 is the directly measured unmasked control. No codec or regeneration is used. "
        "Freed bytes use the harness's method-level state-buffer accounting: the separate honest "
        "reference allocation remains available for pairing. No secret workload or eviction is measured.",
        "",
        "Before timing each point, three fresh nonces must match honest at the actual C and L, "
        "and a separate challenge must match NumPy. All CPU/GPU masked bytes are compared. "
        "Every timed attack is paired with honest on the same GPU and nonce, alternating order, "
        "using the existing 20 ms honest rewarm policy. Raw samples are saved. "
        "Layouts 1 and 4 are tested; latency also tests layout 32.",
        "",
        "The zero-share split-reader row is a control, not an attack that frees memory. If it "
        "already misses the raw-reader deadline, a small positive share missing that deadline "
        "does not isolate the PCIe penalty: it also includes split-reader/compiler overhead. "
        "This experiment measures the existing implementation, not a lower bound on partial offload.",
        "",
        "**Deadline:** D = the smallest all-GPU p99 among the tested layouts on this "
        "same GPU, including the zero-host-share split-reader control if it is faster, "
        "plus the explicitly labelled compute slack. Every candidate baseline has at least "
        "100 samples, meeting the harness's p99 sample-count policy; actual counts are saved. "
        "The table uses attack p95 ≤ D "
        "(the existing partial-budget convention), not attack p5 or an assertion that every "
        "response passes. Slack 0.05 and 0.5 ms illustrate extra tolerance, including RTT "
        "uncertainty; no network latency was measured. A positive result is an observed attack "
        "budget, not a security upper bound. A failed tested layout/share does not rule out better attacks.",
        "",
        "**Do not read this as “above X%, spot checks always catch it.”** A percentile crossing "
        "does not establish a deterministic detection boundary. The response-count column shows "
        "observed deadline acceptance, including occasional misses; finite samples cannot prove "
        "that every future challenge will pass or fail. Masking also does not itself add online "
        "cost to an attacker who stores already-masked host bytes.",
        "",
        "The fastest attack layout is selected separately at each measured share by p95; all "
        "layout records remain in the JSON. Shares are percentages of the entire state, rounded "
        "to whole 64-byte lines. The measured-point and measured-budget tables do not interpolate; "
        "only the separately labelled dense-grid limit section fits between measured shares.",
        "",
        "Paired Δ is the median per-nonce attack-minus-honest difference, using the fastest "
        "standalone raw-reader layout selected before the share scan. It diagnoses timing drift "
        "but does not replace the common deadline D.",
        "",
        repeat_description,
        "", "## Per-point results", "",
        "| run | state | R | regime | C | L | host share | best layout | n | honest D, ms | attack p95, ms | paired Δ, ms "
        "| ≤ D | ≤ D+0.05 ms | ≤ D+0.5 ms | responses ≤ D |",
        "|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|---|---:|"]
    grouped = defaultdict(list)
    for result in results:
        for record in result["records"]:
            key = (record["state_kind"], record["mask_rounds"], record["regime"],
                   record["chains"], record["chain_length"], result["run_id"])
            grouped[key].append(record)
    summary = []
    no_miss_summary = []
    extension_boundaries = []
    common_masked_shares = {slack: None for slack in (0, 0.05, 0.5)}
    ordered_groups = sorted(grouped.items(), key=lambda item: (item[0][:5], run_labels[item[0][5]]))
    for key, records in ordered_groups:
        state, rounds, regime, chains, length, run_id = key
        run_label = run_labels[run_id]
        if run_label == "run 3":
            extension_boundaries.extend(boundary_rows(records, state, rounds, regime))
        baseline = deadline_baseline(records)
        deadline = baseline["timing_ms"]["p99"]
        shares = sorted({record["host_fraction"] for record in records if record["method"] != "honest"})
        best_records = []
        for share in shares:
            candidates = [record for record in records
                          if record["method"] != "honest" and record["host_fraction"] == share]
            best = min(candidates, key=lambda record: record["timing_ms"]["p95"])
            best_records.append(best)
            timing = best["timing_ms"]
            decisions = ["yes" if timing["p95"] <= deadline + slack else "no" for slack in (0, 0.05, 0.5)]
            accepted = sum(sample["response_ms"] <= deadline for sample in best["samples"])
            lines.append(f"| {run_label} | {state} | {rounds} | {regime} | {chains} | {length} | {100 * share:g}% "
                         f"| {best['stride']} | {timing['n']} | {deadline:.6f} | {timing['p95']:.6f} "
                         f"| {best['extra_ms_paired']['median']:+.6f} "
                         f"| {' | '.join(decisions)} | {accepted}/{timing['n']} |")
        largest = []
        for slack in (0, 0.05, 0.5):
            qualifying = [record["gpu_mem_freed_fraction"] for record in best_records
                          if record["timing_ms"]["p95"] <= deadline + slack]
            if qualifying:
                largest.append(f"{100 * max(qualifying):.4g}%")
            else:
                largest.append("none tested")
        summary.append(f"| {run_label} | {state} | {rounds} | {regime} | {' | '.join(largest)} |")
        if rounds:
            for slack in common_masked_shares:
                qualifying_shares = {
                    record["host_fraction"] for record in best_records
                    if record["host_fraction"] > 0 and record["timing_ms"]["p95"] <= deadline + slack}
                if common_masked_shares[slack] is None:
                    common_masked_shares[slack] = qualifying_shares
                else:
                    common_masked_shares[slack] &= qualifying_shares
        no_miss_largest = []
        attacks = [record for record in records if record["method"] != "honest"]
        for slack in (0, 0.05, 0.5):
            qualifying = [record["gpu_mem_freed_fraction"] for record in attacks
                          if record["timing_ms"]["max"] <= deadline + slack]
            if qualifying:
                no_miss_largest.append(f"{100 * max(qualifying):.4g}%")
            else:
                no_miss_largest.append("none tested")
        no_miss_summary.append(
            f"| {run_label} | {state} | {rounds} | {regime} | {' | '.join(no_miss_largest)} |")
    point_start = lines.index("## Per-point results")
    point_lines = lines[point_start:]
    method_start = lines.index("## Method and interpretation")
    method_lines = lines[method_start:point_start]
    lines = lines[:method_start]
    record_count = sum(len(result["records"]) for result in results)
    sample_count = sum(len(record["samples"]) for result in results for record in result["records"])
    paired_count = sum(len(record["samples"]) for result in results for record in result["records"]
                       if record["method"] != "honest")
    if extension_boundaries:
        lines += [
            "## Run 3: above-1% deadline boundary", "",
            "Run 3 is the independent above-1% extension, not pooled with runs 1 or 2. "
            "D is its own fastest measured all-GPU p99. Passing means the best tested layout "
            "has attack p95 ≤ the stated deadline.", "",
            "“First fail” is the smallest failing **positive** share. “Next fail above largest pass” "
            "is the upper endpoint of the local measured bracket. Both are shown because timing "
            "variation can make the measurements non-monotonic. A passing final grid point leaves "
            "the upper boundary unmeasured; a failing zero-share control is not a positive-offload bound. "
            "The pass margin is deadline minus the largest passing share's p95. A margin near zero "
            "is threshold-sensitive; these empirical brackets are not statistical confidence intervals.", "",
            "| state | R | regime | deadline | deadline, ms | largest passing share "
            "| first failing share | next fail above largest pass | interpretation |",
            "|---|---:|---|---|---:|---:|---:|---:|---|",
            *extension_boundaries, ""]
    lines += ["## Largest measured host share meeting each deadline", "",
              f"Audited **{record_count} records**, **{sample_count} saved response samples** and "
              f"**{paired_count} additional paired honest timings**; all answers match.", "",
              "D is the fastest measured all-GPU p99 at that state, regime and mask round. "
              "A share qualifies when its best tested layout has attack p95 ≤ the stated deadline.", ""]
    lines += ["**Largest common positive share passing across every measured masked case shown here:**", ""]
    for slack, shares in common_masked_shares.items():
        largest_common = "none"
        if shares:
            largest_common = f"{100 * max(shares):g}%"
        lines.append(f"- D + {slack:g} ms: **{largest_common}**.")
    lines += ["",
              "| run | state | R | regime | D | D+0.05 ms | D+0.5 ms |",
              "|---|---|---:|---|---:|---:|---:|", *summary, "",
              "“Largest measured” is limited to this grid, not an interpolated boundary or a claim "
              "that every smaller share passes. A passing endpoint leaves the boundary above it "
              "unbracketed. Raw-response audits pass: complete requested grid, "
              "exact answers, retained pairings, fresh timed nonces, source-byte hashes, line-rounded "
              "shares and independently recomputed timing percentiles.", ""]
    lines += ["### Stricter check: no observed deadline misses", "",
              "This uses each layout's maximum saved response, not p95, and permits any tested layout. "
              "It answers “did every saved response pass?” without claiming every future response will pass.", "",
              "| run | state | R | regime | D | D+0.05 ms | D+0.5 ms |",
              "|---|---|---:|---|---:|---:|---:|", *no_miss_summary, ""]
    lines += method_lines
    lines += point_lines
    lines.append("")
    lines += ["## Provenance and reproduction", ""]
    for result in results:
        env = result["env"]
        gpu_uuids = sorted({str(record.get("gpu_uuid")) for record in result["records"]})
        lines.append(f"- `{result['run_id']}`: {env['gpu']}; GPU UUIDs `{', '.join(gpu_uuids)}`; "
                     f"code `{env.get('git_commit')}`; quick={result['quick']}.")
        for state in result["states"]:
            lines.append(f"  - {state['kind']}: {state['bytes']} bytes; "
                         f"source SHA-256 `{state['sha256']}`; cache={state.get('state_cache')}.")
    lines += [
        "", "Runner: `modal run --detach modal_app.py::masked_partial --args "
        "'--shares <comma-separated fractions> --mask-rounds <rounds> --runs 100 --honest-runs 200'` "
        "(run in the shell background; H100, 196608 MiB host memory, 16 CPUs). "
        "The function has a 15-minute ceiling and the child process a 14-minute ceiling.",
        "", f"Regenerate and audit this report with `{shlex.join(reproduce)}`. "
        "`results/latest.json` and README headline blocks are not modified. "
        "No T4 extrapolation, certified acceptance probability, or bound against untested attacks "
        "is claimed.", ""]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", nargs="+", type=Path)
    parser.add_argument("--out", type=Path, default=Path("docs/masked-partial-report.md"))
    parser.add_argument("--bundle", type=Path, help="also package matching state runs into one new standard JSON")
    parser.add_argument("--limits", type=Path, help="prepend generated dense-grid crossing estimates")
    parser.add_argument("--replicates", type=Path, help="prepend the cross-GPU replicate analysis")
    arguments = parser.parse_args()
    paths = arguments.results
    if arguments.bundle:
        paths = [bundle_results(paths, arguments.bundle)]
    limits = None
    if arguments.limits:
        limits = json.loads(arguments.limits.read_text())
        limits["_artifact_path"] = str(arguments.limits)
        limits["_artifact_sha256"] = hashlib.sha256(arguments.limits.read_bytes()).hexdigest()
    replicates = None
    if arguments.replicates:
        replicates = json.loads(arguments.replicates.read_text())
        replicates["_artifact_path"] = str(arguments.replicates)
        replicates["_artifact_sha256"] = hashlib.sha256(arguments.replicates.read_bytes()).hexdigest()
    report = build_report(paths, limits, replicates)
    arguments.out.write_text(report)
    print("audits passed; wrote", arguments.out)


if __name__ == "__main__":
    main()
