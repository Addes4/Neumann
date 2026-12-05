"""Check saved shard coverage and correctness without trusting an empty errors list.

    python -m neumann.audit results/shards/<group>/*.json
"""

import argparse
import json
import math
from pathlib import Path


def record_key(record):
    return (
        record["method"], record.get("state_kind"), record.get("chains"),
        record.get("chain_length"), record.get("stride"), record.get("honest_fraction"),
        record.get("host_fraction"), record.get("mask_rounds") or 0,
    )


def audit_samples(record):
    samples = record.get("samples")
    if samples is None:
        return []
    errors = []
    timing = record["timing_ms"]
    if len(samples) != timing["n"]:
        errors.append("sample count differs from timing n")
    values = [sample["response_ms"] for sample in samples]
    if not values or not all(math.isfinite(value) and value >= 0 for value in values):
        return errors + ["missing or invalid response samples"]
    ordered = sorted(values)
    for name, fraction in (("p1", 0.01), ("p5", 0.05), ("median", 0.5), ("p95", 0.95), ("p99", 0.99)):
        position = (len(ordered) - 1) * fraction
        lower = int(position)
        upper = min(lower + 1, len(ordered) - 1)
        expected = ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)
        if timing.get(name) is not None and not math.isclose(timing[name], expected, rel_tol=1e-10, abs_tol=1e-9):
            errors.append(f"{name} differs from raw response samples")
    nonces = [sample["nonce"] for sample in samples]
    if len(set(nonces)) != len(nonces):
        errors.append("repeated timed nonce within a point")
    for sample in samples:
        paired_answer = sample.get("paired_honest_answer")
        if paired_answer is not None:
            if paired_answer != sample["answer"] or sample.get("paired_answer_matches") is not True:
                errors.append("paired raw answer mismatch")
                break
    return errors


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
    cpu_mode_skips = {record["method"] for record in result.get("skipped", [])
                      if record.get("reason", "").startswith("GPU-only method; CPU mode")}
    for state in result["states"]:
        kind = state["kind"]
        for chains in chain_counts:
            if "calib" in phases and gpu:
                for length in config["lengths"]:
                    if length > 0:
                        add("gather_ceiling", kind, chains, length)
            if "sweep" in phases:
                for method in config["methods"]:
                    if not gpu and method in cpu_mode_skips:
                        continue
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
                        if method in config.get("method_strides", {}):
                            layouts = config["method_strides"][method]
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
                    if config.get("masked_host_attacks"):
                        add("mask_cpu_compute", kind, chains, config["partial_length"], rounds=rounds)
                        if gpu:
                            layouts = [1, 4] if config["item_bytes"] == 64 else [1]
                            for stride in layouts:
                                add("mask_offload_zerocopy", kind, chains, config["partial_length"],
                                    stride=stride, rounds=rounds)
                            stride = 4 if config["item_bytes"] == 64 else 1
                            add("mask_regen_gpu_bulk", kind, chains, config["partial_length"],
                                stride=stride, rounds=rounds)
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
    requested_states = result.get("requested_states", [])
    if isinstance(requested_states, str):
        requested_states = requested_states.split(",")
    missing_states = sorted(set(requested_states) - {state["kind"] for state in result["states"]})
    unfinished = result.get("run_status") not in (None, "completed")
    sample_errors = []
    sample_records_checked = 0
    for record in result["records"]:
        if record.get("samples") is not None:
            sample_records_checked += 1
            errors = audit_samples(record)
            if errors:
                sample_errors.append(dict(record=record_key(record), errors=errors))
    return {
        "run_id": result["run_id"],
        "shard": result.get("shard"),
        "run_status": result.get("run_status", "unknown (legacy result)"),
        "records": len(result["records"]),
        "missing": missing,
        "missing_states": missing_states,
        "unexpected": sorted(actual - expected, key=str),
        "errors": result.get("errors", []),
        "skipped": result.get("skipped", []),
        "failed_checks": failed_checks,
        "wrong_answers": wrong_answers,
        "honest_drift": result.get("analysis", {}).get("honest_drift"),
        "sample_records_checked": sample_records_checked,
        "sample_errors": sample_errors,
        "ok": bool(result["states"]) and not (
            missing or missing_states or failed_checks or wrong_answers or result.get("errors") or unfinished
            or sample_errors
        ),
    }


def audit_group(results, manifest=None):
    """Audit an entire planned sweep; unlike legacy audits, unknown status is incomplete.

    The manifest is immutable launch intent, not a claim that its shards finished.
    ``planned_shards`` lists names and ``shard_states`` maps each name to its requested states.
    """
    errors = []
    required = ("group", "requested_states", "planned_shards", "shard_states", "source_commit",
                "profile", "quick", "gpu", "only", "no_latest", "latest_eligible")
    if not isinstance(manifest, dict):
        errors.append("missing or unknown sweep manifest")
        manifest = {}
    elif manifest.get("manifest_version") != 1:
        errors.append("unknown sweep manifest version")
    for field in required:
        if field not in manifest:
            errors.append(f"manifest missing {field}")
    planned = manifest.get("planned_shards", [])
    requested_states = manifest.get("requested_states", [])
    shard_states = manifest.get("shard_states", {})
    if not isinstance(planned, list) or not planned or not all(isinstance(name, str) and name for name in planned):
        errors.append("manifest planned_shards must be a nonempty list of names")
        planned = []
    if len(set(planned)) != len(planned):
        errors.append("manifest has duplicate planned shards")
    if (not isinstance(requested_states, list) or not requested_states
            or not all(isinstance(state, str) and state for state in requested_states)):
        errors.append("manifest requested_states must be a nonempty list of states")
        requested_states = []
    if not isinstance(shard_states, dict):
        errors.append("manifest shard_states must map shard names to states")
        shard_states = {}
    valid_shard_states = {}
    for name in planned:
        states = shard_states.get(name)
        if not isinstance(states, list) or not states or not all(isinstance(state, str) for state in states):
            errors.append(f"manifest missing requested states for shard {name}")
        else:
            valid_shard_states[name] = states
    if not manifest.get("group") or not manifest.get("source_commit"):
        errors.append("manifest group and source_commit must be known")

    received = {}
    reports = []
    actual_states = set()
    for result in results:
        if not isinstance(result, dict):
            errors.append("invalid shard result: expected an object")
            continue
        name = result.get("shard")
        if not isinstance(name, str) or not name:
            errors.append("invalid shard result: missing shard name")
            continue
        if name in received:
            errors.append(f"duplicate shard {name}")
        received[name] = result
        try:
            report = audit(result)
        except (KeyError, TypeError, ValueError) as error:
            report = {"shard": name, "ok": False, "error": f"invalid shard result: {error}"}
        reports.append(report)
        if result.get("run_status") != "completed":
            errors.append(f"shard {name} status is {result.get('run_status', 'unknown')}")
        try:
            states = {state["kind"] for state in result.get("states", [])}
        except (KeyError, TypeError):
            errors.append(f"shard {name} has invalid states")
            states = set()
        actual_states.update(states)
        expected_states = valid_shard_states.get(name, [])
        if set(expected_states) != states:
            errors.append(f"shard {name} states do not match manifest: expected {expected_states}, got {sorted(states)}")
        for field in ("profile", "quick"):
            if field in manifest and result.get(field) != manifest[field]:
                errors.append(f"shard {name} {field} does not match manifest")
        if manifest.get("source_commit") and result.get("env", {}).get("git_commit") != manifest["source_commit"]:
            errors.append(f"shard {name} source commit does not match manifest")
    missing_shards = sorted(set(planned) - set(received))
    unexpected_shards = sorted(set(received) - set(planned), key=str)
    missing_states = sorted(set(requested_states) - actual_states)
    latest_eligible = (manifest.get("latest_eligible") is True and manifest.get("quick") is False
                       and not manifest.get("only") and manifest.get("no_latest") is False
                       and str(manifest.get("gpu", "")).upper() == "T4" and manifest.get("profile") == "t4"
                       and set(requested_states) == {"kv", "weights"})
    return {
        "group": manifest.get("group"),
        "manifest_known": bool(manifest) and not any(error.startswith("manifest") or error.startswith("unknown")
                                                   for error in errors),
        "planned_shards": planned,
        "received_shards": sorted(received, key=str),
        "missing_shards": missing_shards,
        "unexpected_shards": unexpected_shards,
        "missing_states": missing_states,
        "latest_eligible": latest_eligible,
        "errors": errors,
        "shards": reports,
        "ok": bool(planned) and not (errors or missing_shards or unexpected_shards or missing_states)
              and all(report["ok"] for report in reports),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs="*", type=Path)
    parser.add_argument("--manifest", type=Path, help="require completeness against this sweep manifest")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    manifest_path = args.manifest
    if manifest_path is None:
        manifests = [path for path in args.paths if path.name == "manifest.json"]
        if len(manifests) == 1:
            manifest_path = manifests[0]
    paths = [path for path in args.paths if path.name not in ("manifest.json", "group_audit.json")]
    results = [json.loads(path.read_text()) for path in paths]
    if manifest_path:
        reports = audit_group(results, json.loads(manifest_path.read_text()))
        ok = reports["ok"]
    else:
        if not paths:
            parser.error("provide shard paths or --manifest")
        reports = [audit(result) for result in results]
        ok = all(report["ok"] for report in reports)
    text = json.dumps(reports, indent=2)
    if args.out:
        args.out.write_text(text + "\n")
    print(text)
    if not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
