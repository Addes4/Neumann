"""Benchmark CLI: build real state, prove correctness, then time every method. Writes results JSON.

    python -m neumann.bench --profile cpu          # laptop, tiny state, timings meaningless
    python -m neumann.bench --profile t4           # Colab / Modal T4
    python -m neumann.bench --profile h100

Per state kind: build state -> compress -> correctness (reference vs GPU and CPU builds, decode check) ->
calibration (random-read ceiling) -> sweep over chain length -> partial-cheating curve -> masked state
(PRD addendum v2) -> recompute. A method that fails its pre-timing check is never timed, and every timed
cheater run is paired with an honest run on the same nonce (y compared, both timed, order alternated).
"""

import argparse
import datetime as dt
import gc
import hashlib
import json
import os
import platform
import secrets
import shutil
import subprocess
import sys
import time
import traceback
from pathlib import Path

import numpy as np

from . import codec, methods as M, ref

SCHEMA_VERSION = 2

COMMON = dict(item_bytes=64, warmup=3, warmup_s=0.3, max_seconds=8.0, honest_max_seconds=10.0, mask_seed=0x5EED1234,
              cooperative_decode=True, masked_host_attacks=True,
              hybrid_shares=[0.02, 0.05, 0.1, 0.2, 0.4, 0.6, 0.8, 1.0],
              comp_offload_fractions=[0.05, 0.1, 0.2, 0.4])
PROFILES = {
    "cpu": dict(COMMON, model="Qwen/Qwen2.5-0.5B", kv_seqs=2, seq_len=512, micro_batch=2, max_state_mb=48,
                chains=[256], lengths=[0, 8, 32, 128], runs=7, honest_runs=21, partial_length=32,
                fractions=[0.0, 0.5, 0.9], mask_rounds=[1, 4], hybrid_shares=[0.1, 0.5],
                comp_offload_fractions=[0.1]),
    "t4": dict(COMMON, model="Qwen/Qwen2.5-1.5B", kv_seqs=18, seq_len=2048, micro_batch=2, max_state_mb=None,
               chains=["fill", "warps"], lengths=[0, 16, 64, 256, 1024], runs=30, honest_runs=200,
               partial_length=256, fractions=[0.0, 0.5, 0.75, 0.9, 0.95, 0.99], mask_rounds=[1, 4, 16, 64]),
    "h100": dict(COMMON, model="Qwen/Qwen2.5-7B", kv_seqs=36, seq_len=2048, micro_batch=4, max_state_mb=None,
                 chains=["fill", "warps"], lengths=[0, 16, 64, 256, 1024], runs=30, honest_runs=200,
                 partial_length=256, fractions=[0.0, 0.5, 0.75, 0.9, 0.95, 0.99], mask_rounds=[1, 4, 16, 64]),
}
# --quick: same code paths, smaller state and fewer points. For iterating on a GPU in a few minutes; never headline numbers.
QUICK = dict(lengths=[0, 64, 256], runs=10, honest_runs=50, max_seconds=2.0, honest_max_seconds=2.0, warmup_s=0.1,
             fractions=[0.0, 0.9], mask_rounds=[4], hybrid_shares=[0.1, 0.8, 1.0],
             comp_offload_fractions=[0.1], max_state_mb=512)
PHASES = ["calib", "sweep", "partial", "mask", "recompute"]
SWEEP_METHODS = ["honest", "offload_zerocopy", "offload_naive", "offload_swapin", "compress_perread",
                 "compress_cooperative", "compress_split", "compress_bulk", "cpu_compute", "hybrid_offload_zerocopy",
                 "hybrid_compress_perread", "hybrid_compress_cooperative"]
GPU_ONLY = {"offload_naive", "offload_swapin", "mask_regen_bulk", "hybrid_offload_zerocopy",
            "hybrid_compress_perread", "hybrid_compress_cooperative"}
NAIVE_MAX_LENGTH = 256  # per-step host round trips make longer chains take minutes per run
REWARM_MS = 20.0  # untimed honest GPU work before every timed run (see time_method)
MASKED_CODEC_SAMPLE = 64 << 20  # bytes of masked state the bf16 codec ratio is measured on


def log(*a):
    print(f"[{time.strftime('%H:%M:%S')}]", *a, flush=True)


# ---------------------------------------------------------------- environment


def _run(cmd):
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=30).stdout.strip()
    except Exception:
        return None


def _cpu_name():
    if sys.platform == "darwin":
        return _run(["sysctl", "-n", "machdep.cpu.brand_string"])
    try:
        for line in open("/proc/cpuinfo"):
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or None


def collect_env(be, cpu_be) -> dict:
    import torch

    env = dict(python=sys.version.split()[0], platform=platform.platform(), numpy=np.__version__,
               torch=torch.__version__, torch_cuda=torch.version.cuda, cpu=_cpu_name(), cpu_count=os.cpu_count(),
               cpu_threads_used=cpu_be.threads, cpu_backend_openmp=cpu_be.openmp,
               git_commit=os.environ.get("NEUMANN_GIT_COMMIT") or _run(["git", "rev-parse", "HEAD"]),
               backend=be.kind, item_bytes=be.item_bytes)
    try:
        import transformers

        env["transformers"] = transformers.__version__
    except ImportError:
        pass
    if be.kind == "gpu":
        cp, p = be.cp, be.props
        name = p["name"].decode() if isinstance(p["name"], bytes) else p["name"]
        env.update(gpu=name, gpu_sm_count=p["multiProcessorCount"], gpu_max_threads_per_sm=p["maxThreadsPerMultiProcessor"],
                   gpu_l2_bytes=p["l2CacheSize"], gpu_mem_bytes=p["totalGlobalMem"],
                   gpu_mem_bus_width_bits=p.get("memoryBusWidth"), gpu_mem_clock_khz=p.get("memoryClockRate"),
                   gpu_theoretical_mem_bw_GBps=be.theoretical_bw_GBps(),
                   gpu_compute_capability=f"{p['major']}.{p['minor']}", cupy=cp.__version__,
                   cuda_runtime=cp.cuda.runtime.runtimeGetVersion(), cuda_driver=cp.cuda.runtime.driverGetVersion(),
                   block_max=be.block, kernels=be.kernel_info(),
                   nvidia_smi=_run(["nvidia-smi", "--query-gpu=name,driver_version,memory.total,clocks.max.sm,"
                                    "clocks.max.mem,pcie.link.gen.max,pcie.link.width.max,pcie.link.gen.current,"
                                    "pcie.link.width.current,power.limit", "--format=csv,noheader"]),
                   nvidia_smi_topo=_run(["nvidia-smi", "topo", "-m"]),
                   gpu_uuid=_run(["nvidia-smi", "--query-gpu=uuid", "--format=csv,noheader"]))
        try:
            env["l2_fetch_granularity_bytes"] = cp.cuda.runtime.deviceGetLimit(0x05)
        except Exception:
            pass
    else:
        env["gpu"] = "none (CPU mode)"
    return env


def gpu_snapshot():
    return _run(["nvidia-smi", "--query-gpu=clocks.sm,clocks.mem,temperature.gpu,power.draw,"
                 "clocks_throttle_reasons.active", "--format=csv,noheader"])


# ---------------------------------------------------------------- state


def _state_cache_path(kind, prof):
    root = os.environ.get("NEUMANN_STATE_CACHE")
    if not root:
        return None
    key = (f"v2_{kind}_{prof['model'].replace('/', '--')}_{prof['kv_seqs']}x{prof['seq_len']}"
           f"_mb{prof['micro_batch']}_max{prof['max_state_mb']}")
    return Path(root) / key


def state_cache_config(kind, prof):
    return dict(version=2, kind=kind, model=prof["model"], kv_seqs=prof["kv_seqs"],
                seq_len=prof["seq_len"], micro_batch=prof["micro_batch"], max_state_mb=prof["max_state_mb"])


def build_state(kind, prof, be, need_rebuild=False):
    """Return (x as host uint8 array, info dict, rebuild function or None, model or None).

    If NEUMANN_STATE_CACHE is set, the state's bytes are cached there (x.npy + info.json) and reused by later
    runs with the same model and size, unless a rebuild function is needed (the recompute cheat)."""
    cp = _state_cache_path(kind, prof)
    cache_config = state_cache_config(kind, prof)
    if cp is not None and not need_rebuild and (cp / "info.json").exists() and (cp / "x.npy").exists():
        info = json.loads((cp / "info.json").read_text())
        if info.get("state_cache_config") == cache_config:
            x = np.load(cp / "x.npy", allow_pickle=False)
            if x.dtype == np.uint8 and x.ndim == 1 and x.size % 64 == 0:
                info["state_cache"] = "hit"
                return x, info, None, None
        log("ignoring incompatible state cache:", cp)
    x, info, rebuild, model = _build_state(kind, prof, be)
    info["state_cache_config"] = cache_config
    if cp is not None and os.environ.get("NEUMANN_STATE_CACHE_WRITE", "1") == "1":
        try:
            cp.mkdir(parents=True, exist_ok=True)
            np.save(cp / "x.tmp.npy", x)
            os.replace(cp / "x.tmp.npy", cp / "x.npy")
            (cp / "info.json").write_text(json.dumps(info))
        except OSError as e:
            log("state cache write failed:", repr(e))
    info["state_cache"] = "miss"
    return x, info, rebuild, model


def _build_state(kind, prof, be):
    import torch

    from . import state

    dev = "cuda" if be.kind == "gpu" else "cpu"
    max_bytes = prof["max_state_mb"] << 20 if prof["max_state_mb"] else None
    if kind == "weights":
        _, model = state.load_model(prof["model"], "cpu")
        x, info = state.weight_bytes(model, max_bytes)
        info.update(model=prof["model"], model_revision=getattr(model.config, "_commit_hash", None))
        del model
        gc.collect()
        return x, info, None, None
    tok, model = state.load_model(prof["model"], dev)
    ids, source = state.token_batches(tok, prof["kv_seqs"], prof["seq_len"])
    t = time.perf_counter()
    flat = state.kv_bytes(model, ids, prof["micro_batch"])
    info = state.kv_info(model, ids, source)
    info.update(model=prof["model"], build_seconds=time.perf_counter() - t,
                model_revision=getattr(model.config, "_commit_hash", None),
                micro_batch=prof["micro_batch"],
                token_ids_sha256=hashlib.sha256(memoryview(ids.cpu().numpy())).hexdigest())
    if max_bytes and flat.numel() > max_bytes:
        flat = flat[:max_bytes]
        info["truncated_prefix"] = True
    x = flat.cpu().numpy().copy()
    n = x.size

    def rebuild():
        t = state.kv_bytes(model, ids, prof["micro_batch"])
        return t[:n] if t.numel() > n else t

    del flat
    if dev == "cuda":
        torch.cuda.empty_cache()
    return x, info, rebuild, model


def resolve_chains(spec, be):
    if isinstance(spec, int) or str(spec).isdigit():
        return int(spec)
    if be.kind != "gpu":
        return 256
    fill = be.sm_count * be.max_threads_per_sm
    return {"fill": fill, "warps": fill // 32}[spec]


def regime(C, be):
    if be.kind != "gpu":
        return None
    return "latency" if C * 32 <= be.sm_count * be.max_threads_per_sm else "bandwidth"


# ---------------------------------------------------------------- timing


def stats(ts):
    a = np.asarray(ts)
    p1, p5, p50, p95, p99 = np.percentile(a, [1, 5, 50, 95, 99])
    return dict(median=float(p50), p5=float(p5), p95=float(p95), p1=float(p1), p99=float(p99), mean=float(a.mean()),
                min=float(a.min()), max=float(a.max()), n=int(a.size))


def _timed(m, nonce, C, L):
    m.prepare()
    t0 = time.perf_counter_ns()
    y = m.answer(nonce, C, L)
    return y, (time.perf_counter_ns() - t0) / 1e6


def is_honest(m):
    return m.name == "honest"


def time_method(m, honest, C, L, prof, n_runs, max_seconds):
    """Warm up (by count and by time), then time n_runs fresh nonces. Cheaters are paired with an honest run
    on the same nonce (order alternated): y must match, and both times are kept.
    Raw timed samples are retained in m.last_samples; warmup and rewarm runs are excluded."""
    m.last_samples = []
    t_end, k = time.perf_counter() + prof["warmup_s"], 0
    while k < prof["warmup"] or (time.perf_counter() < t_end and k < 200):
        m.prepare()
        m.answer(secrets.randbits(64), C, L)
        k += 1
    if m.parts:
        for v in m.parts.values():
            v.clear()
    rewarm_ms = prof.get("rewarm_ms", REWARM_MS) if honest.be.kind == "gpu" else 0

    def timed(x, nonce):
        # Every timed run starts right after >= rewarm_ms of untimed honest GPU work (at least one launch), so a
        # cheat that leaves the GPU idle (host compute, per-step round trips) cannot downclock the GPU for the run
        # after it. Same rule for honest and cheaters; it keeps the GPU at its working clocks, which favours
        # cheaters that use the GPU.
        if rewarm_ms:
            t_w = time.perf_counter() + rewarm_ms / 1e3
            while True:
                honest.prepare()
                honest.answer(secrets.randbits(64), C, L)
                if time.perf_counter() >= t_w:
                    break
        return _timed(x, nonce, C, L)

    times, htimes, diffs, ok, checked, spent = [], [], [], True, 0, 0.0
    gc.collect()
    gc.disable()
    try:
        for i in range(n_runs):
            nonce = secrets.randbits(64)
            yh, th = None, None
            if is_honest(m):
                y, t = timed(m, nonce)
            else:
                if i % 2 == 0:
                    y, t = timed(m, nonce)
                    yh, th = timed(honest, nonce)
                else:
                    yh, th = timed(honest, nonce)
                    y, t = timed(m, nonce)
                ok &= y == yh
                checked += 1
                htimes.append(th)
                diffs.append(t - th)
            sample = dict(nonce=f"{nonce:016x}", answer=f"{y:016x}", response_ms=t,
                          paired_honest_answer=None, paired_honest_ms=th, paired_difference_ms=None)
            if not is_honest(m):
                sample.update(paired_honest_answer=f"{yh:016x}", paired_difference_ms=t - th,
                              paired_answer_matches=bool(y == yh))
            m.last_samples.append(sample)
            times.append(t)
            spent += t / 1e3
            if not is_honest(m):
                spent += th / 1e3  # timed work only; rewarm is not counted
            if i + 1 >= 5 and spent > max_seconds:
                break
    finally:
        gc.enable()
    return stats(times), (stats(htimes) if htimes else None), (stats(diffs) if diffs else None), ok, checked


# ---------------------------------------------------------------- main


def latest_eligible(result):
    """Only a complete default GPU run may replace the front-end single-run result.

    Sharded publication is separately gated by the immutable sweep manifest in merge.py.
    Targeted/quick runs retain their named snapshots without changing latest.json.
    """
    profile = result.get("profile")
    config = result.get("config", {})
    if (profile not in PROFILES or profile == "cpu" or result.get("quick") or result.get("shard") or result.get("sharded")
            or result.get("run_status") != "completed" or result.get("errors")
            or result.get("env", {}).get("backend") != "gpu"
            or set(result.get("requested_states", [])) != {"kv", "weights"}
            or set(result.get("phases", [])) != set(PHASES)
            or set(config.get("methods", [])) != set(SWEEP_METHODS)
            or any(config.get(key) != value for key, value in PROFILES[profile].items())):
        return False
    from .audit import audit

    return audit(result)["ok"]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", default="cpu", choices=list(PROFILES))
    ap.add_argument("--states", default="kv,weights")
    ap.add_argument("--methods", default=",".join(SWEEP_METHODS))
    ap.add_argument("--chains", default=None, help="comma list; ints or fill/warps")
    ap.add_argument("--lengths", default=None)
    ap.add_argument("--runs", type=int, default=None)
    ap.add_argument("--item-bytes", type=int, default=None, choices=[16, 64])
    ap.add_argument("--mask-rounds", default=None, help="comma list; 0 or empty disables the masked phase")
    ap.add_argument("--mask-seed", type=lambda v: int(v, 0), default=None)
    ap.add_argument("--phases", default=",".join(PHASES), help="comma list of " + ",".join(PHASES) +
                    " (correctness always runs)")
    ap.add_argument("--quick", action="store_true", help="small state, few points: for iterating, not for headline numbers")
    ap.add_argument("--shard", default="", help="name of this shard when one run is split over several GPUs")
    ap.add_argument("--no-partial", action="store_true")
    ap.add_argument("--no-recompute", action="store_true")
    ap.add_argument("--model", default=None)
    ap.add_argument("--out", default="results")
    ap.add_argument("--no-latest", action="store_true", help="save snapshots without replacing <out>/latest.json")
    ap.add_argument("--tag", default="")
    a = ap.parse_args(argv)

    prof = dict(PROFILES[a.profile])
    if a.quick:
        prof.update(QUICK, kv_seqs=max(2, prof["kv_seqs"] // 3))
        if a.profile == "cpu":
            prof["max_state_mb"] = PROFILES["cpu"]["max_state_mb"]
    for k, v in (("chains", a.chains and a.chains.split(",")), ("runs", a.runs), ("model", a.model),
                 ("item_bytes", a.item_bytes), ("mask_seed", a.mask_seed),
                 ("lengths", a.lengths and [int(v) for v in a.lengths.split(",")]),
                 ("mask_rounds", a.mask_rounds is not None and [int(v) for v in a.mask_rounds.split(",") if int(v)])):
        if v is not None and v is not False and v != "":
            prof[k] = v
    if a.mask_rounds is not None and not prof.get("mask_rounds"):
        prof["mask_rounds"] = []
    method_names = [m for m in a.methods.split(",") if m]
    a.phase_set = {p for p in a.phases.split(",") if p}
    if a.no_partial:
        a.phase_set.discard("partial")
    if a.no_recompute:
        a.phase_set.discard("recompute")
    bad = a.phase_set - set(PHASES)
    if bad:
        ap.error(f"unknown phases {sorted(bad)}; choose from {PHASES}")
    ib = prof["item_bytes"]

    from .backend import CPUBackend, GPUBackend

    cpu_be = CPUBackend(ib)
    be = cpu_be if a.profile == "cpu" else GPUBackend(ib)
    env = collect_env(be, cpu_be)
    log("env:", json.dumps({k: v for k, v in env.items() if k not in ("kernels", "nvidia_smi_topo")}))
    created = dt.datetime.now(dt.timezone.utc)
    gpu_slug = env["gpu"].split("(")[0].strip().replace(" ", "-").replace("NVIDIA-", "") if be.kind == "gpu" else "cpu"
    run_id = (f"{created:%Y%m%dT%H%M%SZ}_{gpu_slug}_{a.profile}{'_quick' if a.quick else ''}"
              f"{('_' + a.tag) if a.tag else ''}{('_' + a.shard) if a.shard else ''}")
    res = dict(schema_version=SCHEMA_VERSION, run_id=run_id, created_utc=created.isoformat(), profile=a.profile,
                quick=a.quick, shard=a.shard or None, phases=sorted(a.phase_set), run_status="running",
                requested_states=[kind for kind in a.states.split(",") if kind],
               env=env, config=dict(prof, methods=method_names, naive_max_length=NAIVE_MAX_LENGTH,
                                    codec_block_bytes=1 << codec.BLOCK_BYTES_LOG2),
               states=[], compression=[], correctness=[], records=[], skipped=[], errors=[])
    out_dir = Path(a.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    def save():
        from . import report

        report.annotate(res)
        p = out_dir / f"{run_id}.json"
        temporary = p.with_suffix(".tmp")
        temporary.write_text(json.dumps(res, indent=1))
        temporary.replace(p)
        if not a.no_latest and latest_eligible(res):
            latest_temporary = out_dir / f"{run_id}_latest.tmp"
            shutil.copy(p, latest_temporary)
            latest_temporary.replace(out_dir / "latest.json")
        return p

    def free_gpu():
        gc.collect()
        if be.kind == "gpu":
            import torch

            torch.cuda.empty_cache()
            be.cp.get_default_memory_pool().free_all_blocks()
            be.cp.get_default_pinned_memory_pool().free_all_blocks()

    def guarded(what, fn, base=None):
        try:
            fn()
        except Exception as e:
            log(f"!! {what} failed: {e!r}")
            res["errors"].append(dict(base or {}, what=what, error=repr(e), traceback=traceback.format_exc()[-3000:]))
        finally:
            free_gpu()
            save()

    for kind in a.states.split(","):
        guarded(f"state {kind}", lambda: run_state(kind, prof, be, cpu_be, env, res, method_names, a, guarded))
        free_gpu()

    res["run_status"] = "completed_with_errors" if res["errors"] else "completed"
    p = save()
    log("wrote", p)
    try:
        from . import report

        for f in report.plots(res, out_dir):
            log("plot", f)
    except Exception as e:
        log("plotting failed:", repr(e))


def run_state(kind, prof, be, cpu_be, env, res, method_names, a, guarded):
    log(f"=== state: {kind}")
    ib = prof["item_bytes"]
    P = a.phase_set
    x, info, rebuild, model = build_state(kind, prof, be, need_rebuild=kind == "kv" and "recompute" in P)
    n_items = x.size // ib
    info.update(kind=kind, bytes=int(x.size), n_items=int(n_items),
                sha256=hashlib.sha256(memoryview(x)).hexdigest())
    log(f"state {kind}: {x.size / 2**20:.1f} MiB, {info}")
    res["states"].append(info)
    base = dict(state_kind=kind, model=info["model"], state_bytes=int(x.size), state_dtype=info.get("dtype"),
                source_state_sha256=info["sha256"],
                gpu=env["gpu"], backend=be.kind, item_bytes=ib, mask_rounds=0, mask_throughput_GBps=None,
                mask_vs_hbm=None)
    chain_list = [resolve_chains(c, be) for c in prof["chains"]]
    L_part = prof["partial_length"]

    t = time.perf_counter()
    comp = codec.encode(x, ib)
    log(f"encoded in {time.perf_counter() - t:.1f}s: ratio {x.size / comp.nbytes:.4f}, {comp.n_exc} exceptions")
    res["compression"] += [dict(r, mask_rounds=0) for r in codec.report(x, comp, kind)]

    # ------------------------------------------------ correctness
    honest = M.Honest(be, x)
    xh = cpu_be.device(x.nbytes)  # host RAM copy for CPU-side cheats (host RAM is free for a cheater)
    cpu_be.upload(xh, x)
    cres = dict(state_kind=kind, checks=[])
    ok_all = True
    for C, L in [(1, 0), (257, 1), (257, 64), (chain_list[0], 16), (chain_list[-1], 32)]:
        for nonce in (secrets.randbits(64), secrets.randbits(64)):
            y_ref, _ = ref.challenge(x, nonce, C, L, ib)
            honest.prepare()
            y = honest.answer(nonce, C, L)
            y_cpu = cpu_be.challenge("raw", [xh.addr, n_items], nonce, C, L)
            ok = y == y_ref == y_cpu
            ok_all &= ok
            cres["checks"].append(dict(what="honest_vs_numpy_reference_and_cpu_build", chains=C, chain_length=L,
                                       nonce=f"{nonce:016x}", y=f"{y:016x}", ok=bool(ok)))
    cres["checks"].append(dict(what="gpu_bulk_decode_equals_state", ok=decode_check(be, comp, honest, n_items, x)))
    log(f"correctness honest vs reference: {'OK' if ok_all else 'FAIL'}; decode {cres['checks'][-1]['ok']}")
    res["correctness"].append(cres)
    if not ok_all or not cres["checks"][-1]["ok"]:
        res["skipped"].append(dict(base, method="*", reason="reference or decode correctness failed; nothing timed"))
        return

    def check(m, h, C):
        done = m.__dict__.setdefault("_checked", set())
        if (C, m.stride) in done:
            return True
        for nonce in (secrets.randbits(64), secrets.randbits(64), secrets.randbits(64)):
            m.prepare()
            y = m.answer(nonce, C, 16)
            h.prepare()
            if y != h.answer(nonce, C, 16):
                return False
        done.add((C, m.stride))
        return True

    def run_point(m, C, L, h=None, n_runs=None):
        h = h or honest
        if m is not h and not check(m, h, C):
            res["skipped"].append(dict(base, method=m.name, chains=C, chain_length=L, stride=m.stride,
                                       reason="answer differs from honest y; not a valid cheat, not timed"))
            log(f"  {m.name} C={C}: WRONG ANSWER, skipped")
            return None
        is_h = is_honest(m)
        st, hst, dst, ok, checked = time_method(m, h, C, L, prof, n_runs or (prof["honest_runs"] if is_h else prof["runs"]),
                                                prof["honest_max_seconds"] if is_h else prof["max_seconds"])
        freed = x.size - m.resident
        rec = dict(base, method=m.name, family=m.family, variant=m.variant, chains=C, chain_length=L, stride=m.stride,
                   block=be.last_block, regime=regime(C, be), honest_fraction=m.honest_fraction,
                    mask_rounds=m.mask_rounds, mask_seed=prof["mask_seed"] if m.mask_rounds else None,
                     timing_ms=st, honest_paired_ms=hst, extra_ms_paired=dst,
                    samples=[dict(sample) for sample in m.last_samples],
                   y_matches_honest=bool(ok), n_checked=None if is_h else checked,
                   gpu_mem_resident_bytes=int(m.resident), gpu_mem_freed_bytes=int(freed),
                   gpu_mem_freed_fraction=freed / x.size,
                   gpu_mem_needed_during_challenge_bytes=int(m.resident + m.challenge_extra),
                   gpu_state_after=gpu_snapshot() if be.kind == "gpu" else None,
                   notes=m.notes + (" CPU mode: timings are not meaningful." if be.kind == "cpu" else ""), **m.extra)
        if m.parts:
            rec["parts_ms_median"] = {k: float(np.median(v)) for k, v in m.parts.items() if v}
        res["records"].append(rec)
        log(f"  {m.name:26s} C={C:<7d} L={L:<5d} s={m.stride:<2d} p={m.honest_fraction} R={m.mask_rounds} "
            f"median {st['median']:9.3f} ms  p5 {st['p5']:9.3f}  p99 {st['p99']:9.3f}  ok={ok} n={st['n']}"
            + (f"  paired-extra {dst['median']:+.3f}" if dst else ""))
        return rec

    # ------------------------------------------------ calibration: random-read ceiling (GPU)
    if be.kind == "gpu" and "calib" in P:
        def calib():
            for C in chain_list:
                for L in [v for v in prof["lengths"] if v > 0]:
                    ts = []
                    for _ in range(10):
                        be.prepare()
                        t0 = time.perf_counter_ns()
                        be.gather(honest.x.addr, n_items, secrets.randbits(64), C, L)
                        ts.append((time.perf_counter_ns() - t0) / 1e6)
                    st = stats(ts)
                    res["records"].append(dict(base, method="gather_ceiling", family="calibration", variant="independent reads",
                                               chains=C, chain_length=L, stride=1, block=be.block_for(C), regime=regime(C, be),
                                               honest_fraction=None, timing_ms=st, y_matches_honest=None,
                                               reads_per_s=C * L / (st["median"] / 1e3),
                                               notes="not a prover: same C x L random line reads, independent addresses "
                                                     "(the GPU's random-read ceiling for this state)"))
                    log(f"  gather_ceiling C={C} L={L}: {st['median']:.3f} ms ({C * L / (st['median'] / 1e3):.3g} reads/s)")
        guarded("calibration", calib, base)

    # ------------------------------------------------ sweep over chain length
    def tuned_hybrid(gm, C, L):
        """Same engineering effort: pick the best CPU share for this (C, L) from a quick scan."""
        best = None
        scan = {}
        for s in prof["hybrid_shares"]:
            hm = M.Hybrid(gm, cpu_be, xh, s)
            if not check(hm, honest, C):
                continue
            ts = [_timed(hm, secrets.randbits(64), C, L)[1] for _ in range(3)]
            scan[s] = float(np.median(ts))
            if best is None or scan[s] < scan[best]:
                best = s
        return best, scan

    for name in (method_names if "sweep" in P else []):
        if name in GPU_ONLY and be.kind != "gpu":
            res["skipped"].append(dict(base, method=name, reason="GPU-only method; CPU mode"))
            continue

        def sweep(name=name):
            m = honest if name == "honest" else make_method(name, be, cpu_be, x, xh, comp, rebuild)
            coop = be.kind == "gpu" and ib == 64 and name in ("honest", "offload_zerocopy", "hybrid_offload_zerocopy")
            if coop and name == "hybrid_offload_zerocopy":
                m.stride = 4  # zero-copy with 4-lane line fetch (one coalesced request per line)
            try:
                for C in chain_list:
                    for L in prof["lengths"]:
                        if name == "offload_naive" and L > NAIVE_MAX_LENGTH:
                            continue
                        if coop and name in ("honest", "offload_zerocopy"):
                            v = honest_variant(be, honest, 4) if name == "honest" else m
                            if name == "offload_zerocopy":
                                m.stride = 4
                            run_point(v, C, L)
                            m.stride = 1
                        if name.startswith("hybrid_"):
                            if L == 0:
                                continue
                            s, scan = tuned_hybrid(m, C, L)
                            if s is None:
                                continue
                            hm = M.Hybrid(m, cpu_be, xh, s)
                            hm.extra["share_scan_ms"] = scan
                            run_point(hm, C, L)
                        else:
                            run_point(m, C, L)
            finally:
                if m is not honest:
                    m.close()

        guarded(f"sweep {name}", sweep, base)

    # ------------------------------------------------ partial cheating curve
    if "partial" in P:
        def strides(C, fam=None):
            """1 = chain per thread; 4 = 4-lane line fetch (raw/split readers, 64-byte lines); 32 = chain per warp,
            only if every chain still gets a resident warp."""
            if be.kind != "gpu":
                return [1]
            out = [1]
            if ib == 64 and fam in (None, "partial_offload"):
                out.append(4)
            if C * 32 <= be.sm_count * be.max_threads_per_sm:
                out.append(32)
            return out

        def ensure_honest():
            have = {(r["chains"], r["chain_length"], r["stride"]) for r in res["records"]
                    if r["method"] == "honest" and r["state_kind"] == kind and not r["mask_rounds"]}
            for C in chain_list:
                if (C, L_part, 1) not in have:
                    run_point(honest, C, L_part)
                for s in strides(C):
                    if s != 1 and (C, L_part, s) not in have:
                        run_point(honest_variant(be, honest, s), C, L_part)

        guarded("partial honest baselines", ensure_honest, base)
        jobs = [("partial_offload", dict(honest_fraction=f)) for f in prof["fractions"]]
        jobs += [("partial_compress", dict(honest_fraction=f)) for f in prof["fractions"]]
        jobs += [("partial_comp_offload", dict(host_fraction=f)) for f in prof["comp_offload_fractions"]]
        for fam, kw in jobs:
            def part(fam=fam, kw=kw):
                m = make_method(fam, be, cpu_be, x, xh, comp, rebuild, **kw)
                try:
                    for C in chain_list:
                        for s in strides(C, fam):
                            m.stride = s
                            run_point(m, C, L_part)
                finally:
                    m.close()

            guarded(f"partial {fam} {kw}", part, base)

    # ------------------------------------------------ masked state (PRD addendum v2, M4b)
    if prof.get("mask_rounds") and "mask" in P:
        guarded("masked phase", lambda: masked_phase(kind, prof, be, cpu_be, x, xh, comp, base, chain_list, res,
                                                     run_point, guarded), base)

    # ------------------------------------------------ recompute (KV only, last)
    if rebuild is not None and "recompute" in P:
        def rec():
            old = dict(prof)
            prof.update(runs=5, warmup=1, warmup_s=0.0)
            try:
                m = M.Recompute(be, rebuild, n_items)
                run_point(m, chain_list[0], L_part)
            finally:
                prof.update(old)

        guarded("recompute", rec, base)
    honest.close()
    xh.close()


def masked_phase(kind, prof, be, cpu_be, x, xh, comp, base, chain_list, res, run_point, guarded):
    ib, seed, L = prof["item_bytes"], prof["mask_seed"], prof["partial_length"]
    n_items, n_words = x.size // ib, x.size // 4
    frames = M.compress_4k(x) if be.kind == "gpu" else None
    bw = be.theoretical_bw_GBps() if be.kind == "gpu" else None
    for R in prof["mask_rounds"]:
        log(f"--- mask R={R}")
        mbase = dict(base, mask_rounds=R, mask_seed=seed)
        # 1) correctness: GPU mask == C++ mask == NumPy mask (slices), honest over the masked state == reference
        xm = x.copy()
        cpu_be.mask_apply(xm.ctypes.data, n_words, seed, R)
        for start in (0, n_words // 2, n_words - 1000):
            assert np.array_equal(xm.view("<u4")[start : start + 1000] ^ x.view("<u4")[start : start + 1000],
                                  ref.mask_words(start, 1000, seed, R)), "C++ mask != NumPy mask"
        hm = M.Honest(be, x, seed, R)
        dec = be.download(hm.x) if be.kind == "gpu" else hm.x.view
        mask_ok = bool(np.array_equal(dec, xm))
        del dec
        y_ref, _ = ref.challenge(xm, 99, 257, 32, ib)
        hm.prepare()
        f_ok = hm.answer(99, 257, 32) == y_ref
        res["correctness"].append(dict(state_kind=kind, mask_rounds=R, checks=[
            dict(what="gpu_mask_equals_cpu_mask_equals_numpy_slices", ok=mask_ok),
            dict(what="honest_over_masked_state_vs_reference", ok=bool(f_ok))]))
        log(f"  masked correctness R={R}: mask {mask_ok}, f {f_ok}")
        try:
            if not mask_ok or not f_ok:
                raise ValueError(f"masked correctness failed at R={R}; nothing timed")
            # 2) masking defeats compression: ratios on the masked state
            if R == prof["mask_rounds"][0] or R == prof["mask_rounds"][-1]:
                # On masked bytes nearly every value is an exception, so encoding the whole state is slow and ~9x
                # its size; a contiguous 64 MiB sample gives the ratio (generic codecs already use samples).
                xs = xm[: min(xm.size, MASKED_CODEC_SAMPLE)]
                cm = codec.encode(xs, ib)
                rows = codec.report(xs, cm, kind)
                on_sample = xs.size < xm.size
                res["compression"] += [dict(r, mask_rounds=R, on_sample=r["on_sample"] or on_sample) for r in rows]
                if cm.nbytes >= xs.size:
                    res["skipped"].append(dict(mbase, method="compress_bulk", reason=f"bf16 codec on the masked state has "
                                               f"ratio {xs.size / cm.nbytes:.3f} (< 1"
                                               f"{', on a 64 MiB sample' if on_sample else ''}): it frees no memory, "
                                               "nothing to time"))
                del cm
            if frames is not None:
                z = sum(len(f) for f in frames)
                res["compression"].append(dict(state_kind=kind, codec="zstd-1_4KB_blocks", mask_rounds=0, raw_bytes=int(x.size),
                                               compressed_bytes=int(z), ratio=x.size / z, freed_fraction=1 - z / x.size,
                                               on_sample=False, random_access_on_gpu=False,
                                               notes="raw (unmasked) state, as stored by mask_regen_bulk"))
            # 3) mask throughput: compute-only generation, and streaming read+unmask (what honest inference pays)
            if be.kind == "gpu":
                gen, stream = [], []
                for _ in range(5):
                    be.sync()
                    t0 = time.perf_counter_ns()
                    be.mask_gen(n_words, seed, R)
                    gen.append((time.perf_counter_ns() - t0) / 1e6)
                    t0 = time.perf_counter_ns()
                    be.mask_stream(hm.x.addr, n_words, seed, R)
                    stream.append((time.perf_counter_ns() - t0) / 1e6)
                g_st, s_st = stats(gen), stats(stream)
                gbps = x.size / (g_st["median"] / 1e3) / 1e9
                res["records"].append(dict(mbase, method="mask_throughput", family="mask", variant="generate, compute only",
                                           chains=None, chain_length=None, stride=None, honest_fraction=None,
                                           timing_ms=g_st, y_matches_honest=None, mask_throughput_GBps=gbps,
                                           mask_vs_hbm=gbps / bw if bw else None, theoretical_mem_bw_GBps=bw,
                                           stream_unmask_ms=s_st, stream_unmask_GBps=x.size / (s_st["median"] / 1e3) / 1e9,
                                           notes="time to generate the mask for the whole state on the GPU (fused CUDA "
                                                 "kernel). mask_vs_hbm = generation rate / theoretical memory bandwidth. "
                                                 "stream_unmask = read masked state + unmask + reduce."))
                log(f"  mask_throughput R={R}: {gbps:.1f} GB/s ({gbps / bw:.2f}x theoretical mem BW), "
                    f"stream-unmask {x.size / (s_st['median'] / 1e3) / 1e9:.1f} GB/s")
            # 4) honest over the masked state, and the two mask cheats
            for C in chain_list:
                run_point(hm, C, L, h=hm)
                if be.kind == "gpu" and ib == 64:
                    run_point(honest_variant(be, hm, 4), C, L, h=hm)
                guarded(f"mask_regen_perread R={R} C={C}", lambda C=C: _run_close(
                    M.MaskRegenPerRead(be, comp, seed, R), lambda m: run_point(m, C, L, h=hm)), mbase)
                if be.kind == "gpu" and ib == 64:
                    guarded(f"mask_regen_cooperative R={R} C={C}", lambda C=C: _run_close(
                        M.MaskRegenCooperative(be, comp, seed, R), lambda m: run_point(m, C, L, h=hm)), mbase)
            if be.kind == "gpu":
                guarded(f"mask_regen_bulk R={R}", lambda: _run_close(
                    M.MaskRegenBulk(be, x, seed, R, frames, workers=cpu_be.threads),
                    lambda m: run_point(m, chain_list[0], L, h=hm)), mbase)
            else:
                res["skipped"].append(dict(mbase, method="mask_regen_bulk", reason="GPU-only method; CPU mode"))

            def run_masked_method(method, layouts=None):
                for chains in chain_list:
                    for stride in layouts or [method.stride]:
                        method.stride = stride
                        run_point(method, chains, L, h=hm)

            guarded(f"mask_cpu_compute R={R}", lambda: _run_close(
                M.MaskedCPUCompute(cpu_be, xm, R), run_masked_method), mbase)
            if be.kind == "gpu":
                layouts = [1, 4] if ib == 64 else [1]
                guarded(f"mask_offload_zerocopy R={R}", lambda: _run_close(
                    M.MaskedZeroCopy(be, xm, R), lambda method: run_masked_method(method, layouts)), mbase)
                guarded(f"mask_regen_gpu_bulk R={R}", lambda: _run_close(
                    M.MaskRegenGPUBulk(be, comp, seed, R), run_masked_method), mbase)
        finally:
            hm.close()
            del xm


def _run_close(m, fn):
    try:
        fn(m)
    finally:
        m.close()


def decode_check(be, comp, honest, n_items, x) -> bool:
    """GPU bulk decode must reproduce the state byte for byte. Compared on the device in chunks (no host copy)."""
    cm = M.CompBulk(be, comp)
    try:
        be.decompress(cm.cargs, n_items, cm.d.addr)
        be.sync()
        if be.kind != "gpu":
            return bool(np.array_equal(cm.d.view, x))
        a, b = honest.x._keep, cm.d._keep
        ch = 256 << 20
        return all(bool((a[o : o + ch] == b[o : o + ch]).all()) for o in range(0, x.size, ch))
    finally:
        cm.close()


def make_method(name, be, cpu_be, x, xh, comp, rebuild, **kw):
    if name == "offload_zerocopy":
        return M.ZeroCopy(be, x, **kw)
    if name == "offload_naive":
        return M.NaiveOffload(be, x)
    if name == "offload_swapin":
        return M.SwapIn(be, x)
    if name == "compress_perread":
        return M.CompPerRead(be, comp, **kw)
    if name == "compress_cooperative":
        return M.CompCooperative(be, comp)
    if name == "compress_split":
        return M.CompSplitReader(be, comp)
    if name == "compress_bulk":
        return M.CompBulk(be, comp)
    if name == "cpu_compute":
        return M.CPUCompute(cpu_be, x, host_buf=xh)
    if name == "hybrid_offload_zerocopy":
        return M.ZeroCopy(be, x)
    if name == "hybrid_compress_perread":
        return M.CompPerRead(be, comp)
    if name == "hybrid_compress_cooperative":
        return M.CompCooperative(be, comp)
    if name == "partial_offload":
        return M.PartialOffload(be, x, **kw)
    if name == "partial_compress":
        return M.PartialComp(be, x, **kw)
    if name == "partial_comp_offload":
        return M.PartialCompOffload(be, x, **kw)
    raise KeyError(name)


def honest_variant(be, honest, stride):
    """Honest kernel in another thread layout (same buffer): stride 4 = 4-lane line fetch, 32 = chain per warp."""
    m = M.Method(be)
    layout = {4: "4 lanes per line fetch", 32: "one chain per warp"}[stride]
    m.name, m.family, m.variant, m.stride = "honest", "honest", f"gpu-resident, {layout}", stride
    m.notes = f"honest kernel, {layout}; the honest baseline at each point is the fastest layout"
    m.resident = honest.resident
    m.mask_rounds = honest.mask_rounds
    m.reader, m.args = honest.reader, honest.args
    return m


if __name__ == "__main__":
    main()
