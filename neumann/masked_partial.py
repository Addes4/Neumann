"""Targeted small-share offload measurements; never publishes latest.json."""

import argparse
import datetime as dt
import gc
import hashlib
import json
import os
import random
import secrets
import time
from pathlib import Path

import numpy as np

from . import bench, methods, ref, report
from .backend import CPUBackend, GPUBackend


def validate_method(method, honest, state, chains, length):
    """Check the actual workload before timing, including independent NumPy checks."""
    checks = []
    for index in range(3):
        nonce = secrets.randbits(64)
        method.prepare()
        answer = method.answer(nonce, chains, length)
        honest.prepare()
        expected = honest.answer(nonce, chains, length)
        check = dict(nonce=f"{nonce:016x}", chains=chains, chain_length=length,
                     answer=f"{answer:016x}", honest_answer=f"{expected:016x}",
                     ok=answer == expected)
        checks.append(check)
        if answer != expected:
            raise ValueError("partial offload differs from honest before timing")
        # A small independent reference check avoids a CPU-sized full GPU workload.
        if index == 0:
            expected_reference, _ = ref.challenge(state, nonce, 257, 32, method.be.item_bytes)
            method.prepare()
            answer_reference = method.answer(nonce, 257, 32)
            checks.append(dict(what="partial_vs_numpy", nonce=f"{nonce:016x}",
                               chains=257, chain_length=32,
                               ok=answer_reference == expected_reference))
            if answer_reference != expected_reference:
                raise ValueError("partial offload differs from NumPy")
    return checks


def make_record(method, honest, state_kind, state_info, chains, length, profile, env):
    is_honest = bench.is_honest(method)
    if is_honest:
        runs = profile["honest_runs"]
        max_seconds = profile["honest_max_seconds"]
    else:
        runs = profile["runs"]
        max_seconds = profile["max_seconds"]
    timing, paired, differences, matches, checked = bench.time_method(
        method, honest, chains, length, profile, runs, max_seconds)
    if not matches:
        raise ValueError("timed answer differs from paired honest answer")
    state_bytes = state_info["bytes"]
    freed_bytes = state_bytes - method.resident
    record = dict(
        state_kind=state_kind, model=state_info["model"], state_bytes=state_bytes,
        state_dtype=state_info.get("dtype"), source_state_sha256=state_info["sha256"],
        gpu=env["gpu"], backend=method.be.kind, item_bytes=method.be.item_bytes,
        method=method.name, family=method.family, variant=method.variant,
        chains=chains, chain_length=length, stride=method.stride,
        block=method.be.last_block, regime=bench.regime(chains, method.be),
        honest_fraction=method.honest_fraction, mask_rounds=method.mask_rounds,
        mask_seed=profile["mask_seed"] if method.mask_rounds else None,
        timing_ms=timing, honest_paired_ms=paired, extra_ms_paired=differences,
        samples=method.last_samples, y_matches_honest=bool(matches),
        n_checked=None if is_honest else checked,
        gpu_mem_resident_bytes=int(method.resident), gpu_mem_freed_bytes=int(freed_bytes),
        gpu_mem_freed_fraction=freed_bytes / state_bytes,
        gpu_mem_needed_during_challenge_bytes=int(method.resident + method.challenge_extra),
        gpu_state_after=bench.gpu_snapshot() if method.be.kind == "gpu" else None,
        notes=method.notes, gpu_uuid=env.get("gpu_uuid"), **method.extra)
    return report.normalize(record)


def utc_now():
    return dt.datetime.now(dt.timezone.utc).isoformat()


def host_info():
    """What we can learn about the machine behind the container (gVisor hides most of it)."""
    info = {key.lower(): os.environ.get(key) for key in ("MODAL_CLOUD_PROVIDER", "MODAL_REGION", "MODAL_TASK_ID")}
    try:
        block = open("/proc/cpuinfo").read().split("\n\n")[0]
        fields = dict(line.split(":", 1) for line in block.splitlines() if ":" in line)
        fields = {key.strip(): value.strip() for key, value in fields.items()}
        info.update(cpu_vendor=fields.get("vendor_id"), cpu_family=fields.get("cpu family"),
                    cpu_model=fields.get("model"), cpu_model_name=fields.get("model name"),
                    cpu_flags_amx="amx_tile" in fields.get("flags", ""),
                    cpu_flags_avx512="avx512f" in fields.get("flags", ""))
    except OSError:
        pass
    try:
        for line in open("/proc/meminfo"):
            if line.startswith("MemTotal"):
                info["mem_total_kb"] = int(line.split()[1])
    except OSError:
        pass
    return info


def host_probe(backend, label, size_mib=256, repeats=7):
    """Bulk pinned host<->GPU copy speed, so each container's host link can be compared (GB/s, median)."""
    probe = dict(label=label, utc=utc_now(), size_mib=size_mib)
    if backend.kind != "gpu":
        return probe
    cp = backend.cp
    nbytes = size_mib << 20
    host = cp.cuda.alloc_pinned_memory(nbytes)
    host_view = np.frombuffer(host, dtype=np.uint8, count=nbytes)
    host_view[:] = 1
    device = cp.empty(nbytes, dtype=cp.uint8)
    for direction in ("h2d", "d2h"):
        speeds = []
        for _ in range(repeats):
            start, stop = cp.cuda.Event(), cp.cuda.Event()
            start.record()
            if direction == "h2d":
                device.data.copy_from_host(host_view.ctypes.data, nbytes)
            else:
                device.data.copy_to_host(host_view.ctypes.data, nbytes)
            stop.record()
            stop.synchronize()
            speeds.append(nbytes / (cp.cuda.get_elapsed_time(start, stop) / 1e3) / 1e9)
        probe[f"{direction}_GBps"] = float(np.median(speeds))
    del device, host_view, host
    cp.get_default_memory_pool().free_all_blocks()
    return probe


def save_result(result, path):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(result, indent=1) + "\n")
    temporary.replace(path)


def run_state(kind, profile, backend, cpu_backend, env, arguments, result, path):
    state, info, _, model = bench.build_state(kind, profile, backend)
    del model
    gc.collect()
    if backend.kind == "gpu":
        import torch

        torch.cuda.empty_cache()
    info.update(kind=kind, bytes=int(state.size), n_items=int(state.size // backend.item_bytes),
                sha256=hashlib.sha256(memoryview(state)).hexdigest())
    result["states"].append(info)
    chains_list = [bench.resolve_chains(value, backend) for value in profile["chains"]]
    for rounds in arguments.mask_rounds:
        masked = state.copy()
        if rounds:
            cpu_backend.mask_apply(masked.ctypes.data, masked.size // 4, profile["mask_seed"], rounds)
            for start in (0, masked.size // 8, masked.size // 4 - 1000):
                actual = masked.view("<u4")[start:start + 1000] ^ state.view("<u4")[start:start + 1000]
                assert np.array_equal(actual, ref.mask_words(start, 1000, profile["mask_seed"], rounds))
        honest = methods.Honest(backend, state, profile["mask_seed"], rounds)
        try:
            # Chunking limits transient RAM while proving all CPU/GPU masked bytes agree.
            chunk_bytes = 64 << 20
            for offset in range(0, masked.size, chunk_bytes):
                if backend.kind == "gpu":
                    actual = honest.x._keep[offset:offset + chunk_bytes].get()
                else:
                    actual = honest.x.view[offset:offset + chunk_bytes]
                assert np.array_equal(actual, masked[offset:offset + chunk_bytes])
            for chains in chains_list:
                layouts = [1]
                if backend.kind == "gpu":
                    layouts.append(4)
                    if bench.regime(chains, backend) == "latency":
                        layouts.append(32)
                if arguments.layouts:
                    layouts = arguments.layouts
                for stride in layouts:
                    honest.stride = stride
                    checks = validate_method(honest, honest, masked, chains, arguments.length)
                    result["correctness"].append(dict(state_kind=kind, mask_rounds=rounds,
                                                       method="honest", stride=stride, checks=checks))
                    started = utc_now()
                    record = make_record(honest, honest, kind, info, chains, arguments.length, profile, env)
                    record.update(t_start_utc=started, t_end_utc=utc_now(), order_index=len(result["records"]))
                    result["records"].append(record)
                    bench.log(kind, "honest", "R", rounds, "C", chains, "stride", stride,
                              "p99", record["timing_ms"]["p99"])
                    save_result(result, path)
                # Pair every attack with the fastest measured honest layout on this same GPU.
                baselines = [record for record in result["records"]
                             if record["state_kind"] == kind and record["mask_rounds"] == rounds
                             and record["chains"] == chains and record["method"] == "honest"]
                best_honest = min(baselines, key=lambda record: record["timing_ms"]["p99"])
                honest.stride = best_honest["stride"]
                shares = list(arguments.shares)
                if arguments.shuffle_seed is not None:
                    # Shuffled share order, so drift or a burst of interference does not line up with share.
                    random.Random(f"{arguments.shuffle_seed}-{kind}-{rounds}-{chains}").shuffle(shares)
                result.setdefault("share_order", []).append(dict(state_kind=kind, mask_rounds=rounds,
                                                                 chains=chains, shares=shares))
                for share in shares:
                    attack = methods.MaskedPartialOffload(backend, masked, share, rounds)
                    try:
                        for stride in layouts:
                            attack.stride = stride
                            checks = validate_method(attack, honest, masked, chains, arguments.length)
                            result["correctness"].append(dict(
                                state_kind=kind, mask_rounds=rounds, method=attack.name,
                                host_fraction=share, chains=chains, stride=stride, checks=checks))
                            started = utc_now()
                            record = make_record(attack, honest, kind, info, chains, arguments.length, profile, env)
                            record.update(t_start_utc=started, t_end_utc=utc_now(),
                                          order_index=len(result["records"]))
                            result["records"].append(record)
                            bench.log(kind, "partial", "R", rounds, "C", chains, "share", share,
                                      "stride", stride, "p95", record["timing_ms"]["p95"])
                            save_result(result, path)
                    finally:
                        attack.close()
            result["correctness"].append(dict(state_kind=kind, mask_rounds=rounds, checks=[
                dict(what="all_masked_bytes_equal_cpu_and_gpu", ok=True)]))
        finally:
            honest.close()
            del masked
        if backend.kind == "gpu":
            backend.cp.get_default_memory_pool().free_all_blocks()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=list(bench.PROFILES), default="h100")
    parser.add_argument("--states", default="kv,weights")
    parser.add_argument("--shares", default="0.001,0.0025,0.005,0.0075,0.01")
    parser.add_argument("--mask-rounds", default="0,4")
    parser.add_argument("--chains", default="fill,warps")
    parser.add_argument("--length", type=int, default=256)
    parser.add_argument("--runs", type=int, default=100)
    parser.add_argument("--honest-runs", type=int, default=200)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--layouts", default="", help="comma list of strides for every regime (default: 1,4 and 32 for latency)")
    parser.add_argument("--shuffle-seed", default=None, help="shuffle the share order with this seed")
    parser.add_argument("--out", default="results/masked-partial")
    arguments = parser.parse_args(argv)
    arguments.shares = [float(value) for value in arguments.shares.split(",")]
    arguments.mask_rounds = [int(value) for value in arguments.mask_rounds.split(",")]
    arguments.layouts = [int(value) for value in arguments.layouts.split(",")] if arguments.layouts else []
    if any(not 0 <= share <= 1 for share in arguments.shares):
        parser.error("shares must be in [0, 1]")
    profile = dict(bench.PROFILES[arguments.profile])
    if arguments.quick:
        profile.update(bench.QUICK, kv_seqs=max(2, profile["kv_seqs"] // 3))
    profile.update(runs=arguments.runs, honest_runs=arguments.honest_runs,
                   chains=arguments.chains.split(","), lengths=[arguments.length],
                   mask_rounds=arguments.mask_rounds, host_fractions=arguments.shares,
                   fractions=[1 - share for share in arguments.shares],
                   partial_length=arguments.length, methods=["honest", "partial_offload"],
                   max_seconds=30.0, honest_max_seconds=30.0,
                   layouts=arguments.layouts or None, shuffle_seed=arguments.shuffle_seed)
    cpu_backend = CPUBackend(profile["item_bytes"])
    backend = cpu_backend
    if arguments.profile != "cpu":
        backend = GPUBackend(profile["item_bytes"])
    env = bench.collect_env(backend, cpu_backend)
    env["host"] = host_info()
    bench.log("env", json.dumps({key: value for key, value in env.items() if key != "kernels"}))
    created = dt.datetime.now(dt.timezone.utc)
    run_id = f"{created:%Y%m%dT%H%M%SZ}_{arguments.profile}_masked-partial_{arguments.states.replace(',', '-')}"
    result = dict(schema_version=bench.SCHEMA_VERSION, run_id=run_id,
                  created_utc=created.isoformat(), profile=arguments.profile, quick=arguments.quick,
                  requested_states=arguments.states.split(","), phases=["partial"],
                  run_status="running", env=env, config=profile, states=[], records=[],
                  correctness=[], compression=[], skipped=[], errors=[],
                  experiment="masked-partial", source_policy="same GPU, no latest publication",
                  host_probes=[host_probe(backend, "start")])
    directory = Path(arguments.out)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{run_id}.json"
    try:
        for kind in arguments.states.split(","):
            run_state(kind, profile, backend, cpu_backend, env, arguments, result, path)
            result["host_probes"].append(host_probe(backend, f"after {kind}"))
        result["run_status"] = "completed"
        report.annotate(result)
    except Exception as error:
        result["run_status"] = "failed"
        result["errors"].append(dict(error=repr(error)))
        raise
    finally:
        save_result(result, path)
    bench.log("wrote", path)


if __name__ == "__main__":
    main()
