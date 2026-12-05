"""Isolated cached-real-state experiment; never publishes results/latest.json.

Run GPU tests first, then a quick experiment (launch commands in the handoff).
No state builder or model downloader is called. Only one candidate compressed
representation and its GPU buffers coexist with the honest state at a time.
"""

import datetime as dt
import gc
import hashlib
import json
import os
import secrets
import subprocess
import sys
import traceback
from pathlib import Path

import modal

app = modal.App("neumann-codec-lines-experiment")
base = (
    modal.Image.from_registry("nvidia/cuda:12.8.1-devel-ubuntu24.04", add_python="3.12")
    .pip_install("numpy", "cupy-cuda12x", "pytest", "zstandard", "lz4", "matplotlib", "pyarrow")
)
full = base.pip_install("torch", index_url="https://download.pytorch.org/whl/cu128").pip_install(
    "transformers", "accelerate", "huggingface_hub"
)
ignore = [".venv", ".git", "results", "logs", "**/__pycache__", ".pytest_cache", "docs", "*.ipynb", ".claude"]
full_image = full.add_local_dir(".", "/repo", ignore=ignore)
cache = modal.Volume.from_name("neumann-cache", create_if_missing=True)
QUICK_STATE_BYTES = 512 << 20
SOURCE_FILES = [
    "neumann/codec_lines.py", "neumann/codec_lines_gpu.py",
    "neumann/kernels.cu", "neumann/backend.py", "neumann/codec.py",
    "neumann/methods.py", "neumann/bench.py", "neumann/ref.py",
    "experiments/codec_lines_app.py", "tests/test_codec_lines_gpu.py",
]


def source_hashes(root):
    return {
        name: hashlib.sha256((Path(root) / name).read_bytes()).hexdigest()
        for name in SOURCE_FILES
    }


def load_cached_state(kind, quick, root="/cache/state", profile_name="t4"):
    import numpy as np

    from neumann.bench import PROFILES, state_cache_config

    if kind not in ("weights", "kv"):
        raise ValueError("--states must be weights or kv (one state per experiment)")
    if profile_name not in ("t4", "h100"):
        raise ValueError("profile must be t4 or h100")
    profile = PROFILES[profile_name]
    model = profile["model"]
    stem = f"{kind}_{model.replace('/', '--')}_{profile['kv_seqs']}x{profile['seq_len']}"
    candidates = [
        Path(root) / f"v2_{stem}_mb{profile['micro_batch']}_maxNone",
        Path(root) / f"{stem}_maxNone",
        Path(root) / f"{stem}_mb{profile['micro_batch']}_maxNone",
    ]
    rejected = []
    for directory in candidates:
        try:
            info = json.loads((directory / "info.json").read_text())
            if not isinstance(info, dict):
                raise ValueError("cache metadata must be a JSON object")
            if info.get("model") != model or info.get("truncated_prefix", False):
                raise ValueError("not the requested untruncated native model state")
            if info.get("dtype") != "bfloat16":
                raise ValueError("expected native bfloat16 state")
            versioned = directory.name.startswith("v2_")
            if versioned and info.get("state_cache_config") != state_cache_config(kind, profile):
                raise ValueError("versioned cache configuration differs from the requested full state")
            if not versioned and kind == "kv":
                if info.get("sequences") != profile["kv_seqs"] or info.get("seq_len") != profile["seq_len"]:
                    raise ValueError("legacy cache is not the requested full KV configuration")
            full = np.load(directory / "x.npy", mmap_mode="r", allow_pickle=False)
            if full.dtype != np.uint8 or full.ndim != 1 or not full.size or full.size % 64:
                raise ValueError("expected nonempty flat uint8 native bytes, divisible by 64")
            used_bytes = min(full.size, QUICK_STATE_BYTES) if quick else full.size
            state = full[:used_bytes]
            info = dict(
                info, kind=kind, bytes=int(state.size), n_items=int(state.size // 64),
                cached_full_bytes=int(full.size), cache_path=str(directory),
                cache_format="v2" if versioned else "legacy",
                legacy_microbatch_layout_unverified=not versioned and kind == "kv",
                state_cache="read_only_hit", truncated_prefix=state.size < full.size,
                truncation_limit_bytes=QUICK_STATE_BYTES if quick else None,
                native_prefix=True, tiled=False,
                sha256=hashlib.sha256(memoryview(state)).hexdigest(),
            )
            return state, info
        except (OSError, ValueError, TypeError, EOFError) as error:
            rejected.append(f"{directory}: {error}")
    raise FileNotFoundError(
        "No compatible EXISTING full cached state; refusing to download/build a model.\n"
        + "\n".join(rejected)
    )


def release_gpu(be):
    be.sync()
    gc.collect()
    be.cp.get_default_memory_pool().free_all_blocks()
    be.cp.get_default_pinned_memory_pool().free_all_blocks()


def record_check(result, check):
    if not result["correctness"]:
        result["correctness"].append(dict(state_kind=check["state_kind"], checks=[]))
    result["correctness"][0]["checks"].append(check)


def verify_chains(method, honest, state, result):
    import numpy as np

    from neumann import ref

    be = honest.be
    for chains, length, nonce in [(1, 0, 0), (257, 1, 1), (33, 17, 0xDEADBEEFCAFEF00D)]:
        expected, expected_chains = ref.challenge(state, nonce, chains, length, be.item_bytes)
        output = be.device(chains * 8)
        try:
            method.prepare()
            if method is honest:
                be.launch("raw", honest.args, nonce, chains, length, honest.stride, output.addr)
            else:
                method.launch(nonce, chains, length, out=output.addr)
            actual = be.result()
            actual_chains = be.download(output).view(np.uint64)
            ok = actual == expected and np.array_equal(actual_chains, expected_chains)
            record_check(result, dict(
                state_kind=result["requested_states"][0], method=method.name,
                stride=method.stride, what="per_chain_vs_numpy", nonce=f"{nonce:016x}",
                chains=chains, chain_length=length, answer=f"{actual:016x}",
                reference_answer=f"{expected:016x}", ok=bool(ok),
            ))
            if not ok:
                raise AssertionError(f"{method.name} differs from NumPy")
        finally:
            output.close()


def time_points(method, honest, state, profile, result):
    from neumann import bench

    be = honest.be
    info = result["states"][0]
    runs = profile["runs"]
    max_seconds = profile["max_seconds"]
    if method.family == "honest":
        runs = profile["honest_runs"]
        max_seconds = profile["honest_max_seconds"]
    for specification in profile["chains"]:
        chains = bench.resolve_chains(specification, be)
        for length in profile["lengths"]:
            timing, paired, differences, ok, checked = bench.time_method(
                method, honest, chains, length, profile,
                runs, max_seconds,
            )
            samples = [dict(sample) for sample in method.last_samples]
            # All methods, including the honest-layout views, take the paired path.
            if checked != len(samples):
                raise AssertionError("every timed answer must have a paired honest answer")
            if bench.stats([sample["response_ms"] for sample in samples]) != timing:
                raise AssertionError("raw samples do not reproduce timing statistics")
            record = dict(
                state_kind=info["kind"], model=info["model"], state_bytes=int(state.size),
                state_dtype=info["dtype"], source_state_sha256=info["sha256"],
                gpu=result["env"]["gpu"], gpu_uuid=result["env"].get("gpu_uuid"),
                backend="gpu", item_bytes=be.item_bytes,
                method="honest" if method.family == "honest" else method.name,
                family=method.family, variant=method.variant, stride=method.stride,
                chains=chains, chain_length=length, block=be.block_for(chains * method.stride),
                regime=bench.regime(chains, be), mask_rounds=0, honest_fraction=None,
                timing_ms=timing, honest_paired_ms=paired, extra_ms_paired=differences,
                samples=samples, y_matches_honest=bool(ok), n_checked=checked,
                gpu_mem_resident_bytes=int(method.resident),
                gpu_mem_freed_bytes=int(state.size - method.resident),
                gpu_mem_freed_fraction=1 - method.resident / state.size,
                gpu_mem_needed_during_challenge_bytes=int(method.resident + method.challenge_extra),
                notes=method.notes, experimental=True, **method.extra,
            )
            result["records"].append(record)
            print(
                f"{info['kind']} {method.name} stride={method.stride} C={chains} L={length} "
                f"median_ms={timing['median']:.6f} paired_ok={ok} n={checked} "
                f"state_sha256={info['sha256']}", flush=True,
            )
            if not ok:
                raise AssertionError(f"timed {method.name} answer differs from paired honest")


def time_hybrid_points(method, honest, state, profile, result, cpu_be, host):
    import numpy as np

    from neumann import bench, methods
    from neumann.codec_lines_gpu import CompLines

    class LinesHybrid(methods.Hybrid):
        def answer(self, nonce, chains, length):
            gpu_chains = chains - int(round(chains * self.cpu_share))
            if gpu_chains:
                self.g.launch(nonce, gpu_chains, length)
            cpu_answer = self.cpu.challenge(
                "raw", [self.xh.addr, self.n], nonce, chains, length, first=gpu_chains,
            )
            return (self.be.result() if gpu_chains else 0) ^ cpu_answer

    hybrid_class = LinesHybrid if isinstance(method, CompLines) else methods.Hybrid
    for specification in profile["chains"]:
        chains = bench.resolve_chains(specification, honest.be)
        for length in profile["lengths"]:
            if length == 0:
                continue
            scan = {}
            for share in profile["hybrid_shares"]:
                hybrid = hybrid_class(method, cpu_be, host, share)
                timings = []
                for _ in range(3):
                    nonce = secrets.randbits(64)
                    answer, elapsed = bench._timed(hybrid, nonce, chains, length)
                    honest.prepare()
                    if answer != honest.answer(nonce, chains, length):
                        raise AssertionError(f"{hybrid.name} tuning answer differs from honest")
                    timings.append(elapsed)
                scan[share] = float(np.median(timings))
            best_share = min(scan, key=scan.get)
            hybrid = hybrid_class(method, cpu_be, host, best_share)
            hybrid.extra["share_scan_ms"] = scan
            point_profile = dict(profile, chains=[chains], lengths=[length])
            time_points(hybrid, honest, state, point_profile, result)


def compression_record(state, compressed, kind, codec_name):
    row = dict(
        state_kind=kind, codec=codec_name, raw_bytes=int(state.size),
        compressed_bytes=int(compressed.nbytes), ratio=state.size / compressed.nbytes,
        freed_fraction=1 - compressed.nbytes / state.size, item_bytes=64,
        block_shift=compressed.block_shift, items_bytes=int(compressed.items.nbytes),
        codebook_bytes=int(compressed.cb.nbytes), on_sample=False,
        random_access_on_gpu=True, mask_rounds=0,
    )
    if codec_name == "bf16_exp4_line_fallback":
        row.update(
            raw_fallback_bytes=int(compressed.raw_lines.nbytes),
            n_fallback=compressed.n_fallback,
            fallback_fraction=compressed.n_fallback / compressed.n_items,
        )
    else:
        row.update(exception_table_bytes=int(compressed.exc.nbytes), n_exceptions=compressed.n_exc)
    return row


def run_experiment(quick, kind, result, profile_name):
    from neumann import bench, codec, codec_lines, methods
    from neumann.backend import CPUBackend, GPUBackend
    from neumann.codec_lines_gpu import CompLines, LinesModule, source_sha256

    profile = dict(bench.PROFILES[profile_name])
    if quick:
        profile.update(bench.QUICK)
    else:
        # Cover the headline length and the shorter window-sensitive point
        # without letting a single experiment exceed the team's run limit.
        profile["lengths"] = [256, 1024]
    profile.update(phases=["sweep"], rewarm_ms=bench.REWARM_MS)
    result["config"] = dict(
        profile, cached_full_state_required=True,
        methods=["honest", "compress_lines", "compress_lines_cooperative",
                 "hybrid_compress_lines", "hybrid_compress_lines_cooperative",
                 "compress_perread", "compress_cooperative", "compress_split",
                 "hybrid_compress_perread", "hybrid_compress_cooperative"],
        method_strides={"compress_lines_cooperative": [4]},
    )
    state, info = load_cached_state(kind, quick, profile_name=profile_name)
    result["states"].append(info)
    be = GPUBackend(64)
    cpu_be = CPUBackend(64)
    result["env"] = bench.collect_env(be, cpu_be)
    result["env"]["source_commit"] = result["source_commit"]
    module = LinesModule(be)
    result["env"]["codec_lines_kernels"] = module.kernel_info()
    result["env"]["codec_lines_source_sha256"] = source_sha256()
    honest = methods.Honest(be, state)
    host = cpu_be.device(state.nbytes)
    cpu_be.upload(host, state)
    try:
        for stride in (1, 4):
            honest.stride = stride
            verify_chains(honest, honest, state, result)
        honest.stride = 1

        # Full line-decoder equality is established before any timing.
        compressed = codec_lines.encode(state, 64)
        result["compression"].append(
            compression_record(state, compressed, kind, "bf16_exp4_line_fallback")
        )
        for stride in (1, 4):
            candidate = CompLines(be, compressed, stride=stride, module=module)
            try:
                equal = candidate.check_equal(honest.x)
                record_check(result, dict(
                    state_kind=kind, method=candidate.name, stride=stride,
                    what="full_gpu_decode_byte_equality_vs_honest", ok=equal,
                    checked_bytes=int(state.size), scratch_payload_bytes=8,
                ))
                if not equal:
                    raise AssertionError("full GPU line decode differs from honest state")
                verify_chains(candidate, honest, state, result)
                time_points(candidate, honest, state, profile, result)
                time_hybrid_points(candidate, honest, state, profile, result, cpu_be, host)
            finally:
                candidate.close()
                release_gpu(be)
        del compressed
        for stride in (1, 4):
            view = methods.Method(be)
            view.name, view.family = "honest_layout", "honest"
            view.variant, view.stride = f"gpu-resident-layout-{stride}", stride
            view.reader, view.args = honest.reader, honest.args
            view.resident = honest.resident
            view.notes = "Honest layout timed with paired scalar honest answers, including rewarm."
            time_points(view, honest, state, profile, result)
        # The line representation and its device copies are gone before encoding
        # the old codec, which otherwise increases the full-weights peak memory.
        run_baseline(be, honest, state, profile, result, codec, methods, cpu_be, host)
    finally:
        host.close()
        honest.close()
        release_gpu(be)


def run_baseline(be, honest, state, profile, result, codec, methods, cpu_be, host):
    compressed = codec.encode(state, 64)
    result["compression"].append(compression_record(
        state, compressed, result["requested_states"][0], "bf16_exp4_random_access",
    ))
    for factory in (methods.CompPerRead, methods.CompCooperative, methods.CompSplitReader):
        candidate = factory(be, compressed)
        try:
            # Baseline precheck before timing; every timed answer is paired too.
            for nonce in (0, 1, 0xDEADBEEFCAFEF00D):
                honest.prepare()
                expected = honest.answer(nonce, 257, 17)
                candidate.prepare()
                actual = candidate.answer(nonce, 257, 17)
                ok = actual == expected
                record_check(result, dict(
                    state_kind=result["requested_states"][0], method=candidate.name,
                    what="baseline_vs_honest", nonce=f"{nonce:016x}", ok=ok,
                    answer=f"{actual:016x}", reference_answer=f"{expected:016x}",
                ))
                if not ok:
                    raise AssertionError("baseline differs from honest")
            time_points(candidate, honest, state, profile, result)
            if factory is not methods.CompSplitReader:
                time_hybrid_points(candidate, honest, state, profile, result, cpu_be, host)
        finally:
            candidate.close()
            release_gpu(be)


@app.function(
    gpu="T4", image=full_image, timeout=14 * 60, memory=65536, cpu=8,
    volumes={"/cache": cache},
)
def experiment_remote(
    quick: bool, states: str, commit: str, hashes: dict, tests_only: bool = False, profile_name: str = "t4",
) -> str:
    os.chdir("/repo")
    sys.path.insert(0, "/repo")
    os.environ["NEUMANN_GIT_COMMIT"] = commit
    os.environ["NEUMANN_CACHE"] = "/tmp/neumann-codec-lines"
    os.environ["NEUMANN_REQUIRE_GPU"] = "1"
    created = dt.datetime.now(dt.timezone.utc)
    result = dict(
        schema_version=2, experimental=True, latest_eligible=False,
        run_id=f"{created:%Y%m%dT%H%M%S%fZ}_codec-lines_{states}",
        created_utc=created.isoformat(), quick=quick, profile=f"{profile_name}-cached-experimental",
        phases=["sweep"], run_status="running", requested_states=[states],
        source_commit=commit, source_file_sha256=source_hashes("/repo"),
        env={}, config={}, states=[], compression=[], correctness=[], records=[], skipped=[], errors=[],
    )
    try:
        if result["source_file_sha256"] != hashes:
            raise RuntimeError("local and remote source file SHA256 manifests differ")
        if tests_only:
            completed = subprocess.run(
                ["python", "-m", "pytest", "-q", "-x", "tests/test_codec_lines_gpu.py"],
                cwd="/repo", text=True, capture_output=True,
            )
            result["gpu_tests"] = dict(
                returncode=completed.returncode, stdout=completed.stdout, stderr=completed.stderr,
            )
            print(completed.stdout + completed.stderr, flush=True)
            if completed.returncode:
                raise RuntimeError("codec_lines GPU tests failed")
        else:
            run_experiment(quick, states, result, profile_name)
    except Exception as error:
        result["errors"].append(dict(what="codec-lines experiment", error=repr(error),
                                     traceback=traceback.format_exc()))
    result["run_status"] = "completed_with_errors" if result["errors"] else "completed"
    # Torch's version string can be a TorchVersion subclass. JSON prevents
    # Modal from requiring torch in the local client just to unpickle it.
    return json.dumps(result)


def launch_local(quick, states, gpu, tests_only=False, profile_name="t4"):
    if states not in ("weights", "kv"):
        raise ValueError("--states must be weights or kv")
    if profile_name not in ("t4", "h100") or gpu.upper() != profile_name.upper():
        raise ValueError("GPU and profile must match: T4/t4 or H100/h100")
    root = Path(__file__).resolve().parents[1]
    commit = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True, check=True,
    ).stdout.strip()
    memory = 196608 if profile_name == "h100" else 65536
    cpu = 16 if profile_name == "h100" else 8
    encoded_result = experiment_remote.with_options(gpu=gpu, memory=memory, cpu=cpu).remote(
        quick, states, commit, source_hashes(root), tests_only, profile_name,
    )
    result = json.loads(encoded_result)
    category = "experiments"
    if quick or tests_only:
        category = "quick"
    directory = root / "results" / category / "codec-lines"
    directory.mkdir(parents=True, exist_ok=True)
    suffix = "_gpu-tests" if tests_only else ""
    path = directory / f"{result['run_id']}{suffix}.json"
    path.write_text(json.dumps(result, indent=2) + "\n")
    print(f"{result['run_status']}: {path}; source_commit={commit}")
    if result["errors"]:
        raise RuntimeError(f"experiment failed; full diagnostics saved in {path}")


@app.local_entrypoint()
def gpu_tests(gpu: str = "T4", profile: str = "t4"):
    launch_local(True, "weights", gpu, tests_only=True, profile_name=profile)


@app.local_entrypoint()
def main(quick: bool = False, states: str = "weights", gpu: str = "T4", profile: str = "t4"):
    launch_local(quick, states, gpu, profile_name=profile)
