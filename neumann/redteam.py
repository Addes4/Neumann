"""Isolated adversarial measurements using the unchanged benchmark response timer."""

import argparse
import gc
import hashlib
import json
import os
import secrets
from pathlib import Path

import numpy as np

from . import bench, codec, methods
from .backend import CPUBackend, GPUBackend


def save_result(path, result):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(result, indent=1) + "\n")
    temporary.replace(path)


def measure(method, honest, chains, length, profile):
    for _ in range(3):
        nonce = secrets.randbits(64)
        method.prepare()
        answer = method.answer(nonce, chains, 16)
        honest.prepare()
        assert answer == honest.answer(nonce, chains, 16), method.variant
    honest_method = bench.is_honest(method)
    runs = profile["honest_runs"] if honest_method else profile["runs"]
    cap = profile["honest_max_seconds"] if honest_method else profile["max_seconds"]
    timing, paired, difference, matches, checked = bench.time_method(
        method, honest, chains, length, profile, runs, cap
    )
    assert matches, method.variant
    state_bytes = honest.resident
    record = dict(
        method=method.name, variant=method.variant, stride=method.stride,
        chains=chains, chain_length=length, mask_rounds=method.mask_rounds,
        honest_fraction=method.honest_fraction, timing_ms=timing,
        honest_paired_ms=paired, extra_ms_paired=difference,
        y_matches_honest=matches, n_checked=checked,
        gpu_mem_resident_bytes=method.resident,
        gpu_mem_freed_bytes=state_bytes - method.resident,
        gpu_mem_freed_fraction=1 - method.resident / state_bytes,
        gpu_mem_needed_during_challenge_bytes=method.resident + method.challenge_extra,
        samples=method.last_samples, notes=method.notes, **method.extra,
    )
    if method.be.kind == "gpu":
        record["gpu_state_after"] = bench.gpu_snapshot()
    bench.log(
        method.name, method.variant, f"C={chains} L={length} R={method.mask_rounds}",
        f"fraction={method.honest_fraction} stride={method.stride}",
        f"freed={record['gpu_mem_freed_fraction']:.6f}",
        f"median={timing['median']:.6f} p5={timing['p5']:.6f} p95={timing['p95']:.6f} p99={timing['p99']:.6f}",
    )
    return record


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--profile", default="h100", choices=bench.PROFILES)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--states", default="kv")
    parser.add_argument("--fractions", default="0,0.5,0.9,0.99")
    parser.add_argument("--strides", default="4,8")
    parser.add_argument("--rounds", default="1,0")
    parser.add_argument("--chains", default="fill,warps")
    parser.add_argument("--length", type=int, default=256)
    parser.add_argument("--runs", type=int, default=30)
    parser.add_argument("--cold", action="store_true")
    parser.add_argument("--controls", action="store_true")
    parser.add_argument("--post-baseline", action="store_true")
    parser.add_argument("--honest-strides", default="1,4,8")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    profile = dict(bench.PROFILES[args.profile])
    if args.quick:
        profile.update(bench.QUICK, kv_seqs=max(2, profile["kv_seqs"] // 3))
    profile["runs"] = args.runs
    cpu = CPUBackend(64)
    backend = cpu if args.profile == "cpu" else GPUBackend(64)
    result = dict(
        experiment="redteam", quick=args.quick, config=vars(args), profile=profile,
        env=bench.collect_env(backend, cpu), states=[], records=[], correctness=[],
        gpu_validation=os.environ.get("NEUMANN_REDTEAM_VALIDATION"),
        run_status="running",
    )
    output = Path(args.out)
    output.parent.mkdir(parents=True, exist_ok=True)
    for kind in args.states.split(","):
        raw, info, _, model = bench.build_state(kind, profile, backend)
        del model
        gc.collect()
        info.update(kind=kind, bytes=raw.size, sha256=hashlib.sha256(memoryview(raw)).hexdigest())
        result["states"].append(info)
        bench.log("state", info)
        compressed_suffixes = {}
        for rounds in [int(value) for value in args.rounds.split(",")]:
            honest = methods.Honest(backend, raw, profile["mask_seed"], rounds)
            masked_slice = raw[:64 * 513].copy()
            if rounds:
                cpu.mask_apply(masked_slice.ctypes.data, masked_slice.size // 4, profile["mask_seed"], rounds)
            # Check the actual device's masked prefix independently before measuring.
            actual = backend.download(honest.x, masked_slice.size)
            assert np.array_equal(actual, masked_slice)
            result["correctness"].append(dict(
                state_kind=kind, mask_rounds=rounds,
                what="device_state_prefix_equals_independent_cpu_mask", ok=True,
            ))
            del actual
            chain_counts = [bench.resolve_chains(value, backend) for value in args.chains.split(",")]
            for chains in chain_counts:
                layouts = [int(value) for value in args.honest_strides.split(",")]
                if backend.kind == "cpu":
                    layouts = [1]
                for stride in layouts:
                    if stride == 1:
                        method = honest
                    elif stride == 4:
                        method = bench.honest_variant(backend, honest, 4)
                    else:
                        method = methods.redteam_honest_lanes(honest, stride)
                    record = measure(method, honest, chains, args.length, profile)
                    record["state_kind"] = kind
                    result["records"].append(record)
                    save_result(output, result)
            if args.controls:
                if 0.0 not in compressed_suffixes:
                    compressed_suffixes[0.0] = codec.encode(raw, 64)
                if rounds:
                    control = methods.MaskRegenCooperative(
                        backend, compressed_suffixes[0.0], profile["mask_seed"], rounds
                    )
                else:
                    control = methods.CompCooperative(backend, compressed_suffixes[0.0])
                try:
                    for chains in chain_counts:
                        record = measure(control, honest, chains, args.length, profile)
                        record["state_kind"] = kind
                        result["records"].append(record)
                        save_result(output, result)
                finally:
                    control.close()
            for fraction in [float(value) for value in args.fractions.split(",")]:
                if fraction not in compressed_suffixes:
                    prefix_lines = int(round(raw.size // 64 * fraction))
                    tail = raw[prefix_lines * 64:]
                    if not tail.size:
                        tail = raw[:64]
                    compressed_suffixes[fraction] = codec.encode(tail, 64)
                for stride in [int(value) for value in args.strides.split(",")]:
                    if backend.kind == "cpu" and stride != 1:
                        continue
                    method = methods.RedteamPartialCompression(
                        backend, raw, profile["mask_seed"], rounds, fraction, stride, cold=args.cold,
                        compressed=compressed_suffixes[fraction],
                    )
                    try:
                        for chains in chain_counts:
                            record = measure(method, honest, chains, args.length, profile)
                            record["state_kind"] = kind
                            result["records"].append(record)
                            save_result(output, result)
                    finally:
                        method.close()
                        gc.collect()
                        if backend.kind == "gpu":
                            backend.cp.get_default_memory_pool().free_all_blocks()
            if args.post_baseline:
                for chains in chain_counts:
                    method = honest
                    if backend.kind == "gpu":
                        method = bench.honest_variant(backend, honest, 4)
                    record = measure(method, honest, chains, args.length, profile)
                    record["state_kind"] = kind
                    record["baseline_phase"] = "post"
                    result["records"].append(record)
                    save_result(output, result)
            honest.close()
    result["run_status"] = "completed"
    if backend.kind == "gpu":
        result["env"]["kernels"] = backend.kernel_info()
    save_result(output, result)


if __name__ == "__main__":
    main()
