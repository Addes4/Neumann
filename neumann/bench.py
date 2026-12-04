"""Benchmark CLI: build real state, prove correctness, then time every method. Writes results JSON.

    python -m neumann.bench --profile cpu          # laptop, tiny state, timings meaningless
    python -m neumann.bench --profile t4           # Colab / Modal T4
    python -m neumann.bench --profile h100

Order per state kind: build state -> compress -> correctness (reference vs GPU, every method vs honest)
-> timing sweeps. A method that fails correctness is never timed.
"""

import argparse
import datetime as dt
import gc
import json
import os
import platform
import secrets
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from . import codec, methods as M, ref

SCHEMA_VERSION = 1

PROFILES = {
    "cpu": dict(model="Qwen/Qwen2.5-0.5B", kv_seqs=2, seq_len=512, micro_batch=2, max_state_mb=48,
                chains=[256], lengths=[0, 8, 32, 128], runs=7, warmup=1, max_seconds=5.0, partial_length=32,
                fractions=[0.0, 0.5, 0.9]),
    "t4": dict(model="Qwen/Qwen2.5-1.5B", kv_seqs=18, seq_len=2048, micro_batch=2, max_state_mb=None,
               chains=["fill", "warps"], lengths=[0, 16, 64, 256, 1024], runs=30, warmup=3, max_seconds=8.0,
               partial_length=256, fractions=[0.0, 0.5, 0.75, 0.9, 0.95, 0.99]),
    "h100": dict(model="Qwen/Qwen2.5-7B", kv_seqs=36, seq_len=2048, micro_batch=4, max_state_mb=None,
                 chains=["fill", "warps"], lengths=[0, 16, 64, 256, 1024], runs=30, warmup=3, max_seconds=8.0,
                 partial_length=256, fractions=[0.0, 0.5, 0.75, 0.9, 0.95, 0.99]),
}
SWEEP_METHODS = ["honest", "offload_zerocopy", "offload_naive", "offload_swapin", "compress_perread",
                 "compress_bulk", "cpu_compute"]
NAIVE_MAX_LENGTH = 256  # per-step host round trips make longer chains take minutes per run


def log(*a):
    print(f"[{time.strftime('%H:%M:%S')}]", *a, flush=True)


# ---------------------------------------------------------------- environment


def _run(cmd):
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=30).stdout.strip()
    except Exception:
        return None


def collect_env(be, cpu_be) -> dict:
    import torch

    env = dict(
        python=sys.version.split()[0],
        platform=platform.platform(),
        numpy=np.__version__,
        torch=torch.__version__,
        torch_cuda=torch.version.cuda,
        cpu=_cpu_name(),
        cpu_count=os.cpu_count(),
        cpu_backend_openmp=cpu_be.openmp,
        git_commit=os.environ.get("NEUMANN_GIT_COMMIT") or _run(["git", "rev-parse", "HEAD"]),
        backend=be.kind,
    )
    try:
        import transformers

        env["transformers"] = transformers.__version__
    except ImportError:
        pass
    if be.kind == "gpu":
        cp, p = be.cp, be.props
        name = p["name"].decode() if isinstance(p["name"], bytes) else p["name"]
        env.update(
            gpu=name,
            gpu_sm_count=p["multiProcessorCount"],
            gpu_max_threads_per_sm=p["maxThreadsPerMultiProcessor"],
            gpu_l2_bytes=p["l2CacheSize"],
            gpu_mem_bytes=p["totalGlobalMem"],
            gpu_mem_bus_width_bits=p.get("memoryBusWidth"),
            gpu_compute_capability=f"{p['major']}.{p['minor']}",
            cupy=cp.__version__,
            cuda_runtime=cp.cuda.runtime.runtimeGetVersion(),
            cuda_driver=cp.cuda.runtime.driverGetVersion(),
            nvidia_smi=_run(["nvidia-smi", "--query-gpu=name,driver_version,memory.total,clocks.max.sm,clocks.max.mem,"
                             "pcie.link.gen.max,pcie.link.width.max", "--format=csv,noheader"]),
        )
    else:
        env["gpu"] = "none (CPU mode)"
    return env


def _cpu_name():
    if sys.platform == "darwin":
        return _run(["sysctl", "-n", "machdep.cpu.brand_string"])
    try:
        for line in open("/proc/cpuinfo"):
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor()


# ---------------------------------------------------------------- state


def build_state(kind, prof, be):
    """Return (x as host uint8 array, info dict, rebuild function or None)."""
    import torch

    from . import state

    dev = "cuda" if be.kind == "gpu" else "cpu"
    max_bytes = prof["max_state_mb"] << 20 if prof["max_state_mb"] else None
    if kind == "weights":
        tok, model = state.load_model(prof["model"], "cpu")
        x, info = state.weight_bytes(model, max_bytes)
        info.update(model=prof["model"])
        del model
        gc.collect()
        return x, info, None, None
    tok, model = state.load_model(prof["model"], dev)
    ids, source = state.token_batches(tok, prof["kv_seqs"], prof["seq_len"])
    t = time.perf_counter()
    flat = state.kv_bytes(model, ids, prof["micro_batch"])
    secs = time.perf_counter() - t
    info = state.kv_info(model, ids, source)
    info.update(model=prof["model"], build_seconds=secs)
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


# ---------------------------------------------------------------- timing


def stats(ts):
    a = np.asarray(ts)
    p5, p50, p95 = np.percentile(a, [5, 50, 95])
    return dict(median=float(p50), p5=float(p5), p95=float(p95), mean=float(a.mean()), min=float(a.min()),
                max=float(a.max()), n=int(a.size))


def time_method(m, honest, chains, length, prof, verify=True):
    for _ in range(prof["warmup"]):
        m.prepare()
        m.answer(secrets.randbits(64), chains, length)
    times, ok, checked = [], True, 0
    t_start = time.perf_counter()
    for i in range(prof["runs"]):
        nonce = secrets.randbits(64)
        m.prepare()
        t0 = time.perf_counter_ns()
        y = m.answer(nonce, chains, length)
        t1 = time.perf_counter_ns()
        times.append((t1 - t0) / 1e6)
        if verify and m is not honest:
            honest.prepare()
            ok &= y == honest.answer(nonce, chains, length)
            checked += 1
        if i + 1 >= 5 and time.perf_counter() - t_start > prof["max_seconds"]:
            break
    return stats(times), ok, checked


# ---------------------------------------------------------------- main


def make_method(name, be, cpu_be, x, comp, rebuild, **kw):
    if name == "honest":
        return M.Honest(be, x)
    if name == "offload_zerocopy":
        return M.ZeroCopy(be, x, **kw)
    if name == "offload_naive":
        return M.NaiveOffload(be, x)
    if name == "offload_swapin":
        return M.SwapIn(be, x)
    if name == "compress_perread":
        return M.CompPerRead(be, comp, **kw)
    if name == "compress_bulk":
        return M.CompBulk(be, comp)
    if name == "cpu_compute":
        return M.CPUCompute(cpu_be, x)
    if name == "recompute":
        return M.Recompute(be, rebuild, x.size // 16)
    if name == "partial_offload":
        return M.PartialOffload(be, x, **kw)
    if name == "partial_compress":
        return M.PartialComp(be, x, **kw)
    raise KeyError(name)


GPU_ONLY = {"offload_naive", "offload_swapin"}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", default="cpu", choices=list(PROFILES))
    ap.add_argument("--states", default="kv,weights")
    ap.add_argument("--methods", default=",".join(SWEEP_METHODS))
    ap.add_argument("--chains", default=None, help="comma list; ints or fill/warps")
    ap.add_argument("--lengths", default=None)
    ap.add_argument("--runs", type=int, default=None)
    ap.add_argument("--no-partial", action="store_true")
    ap.add_argument("--no-recompute", action="store_true")
    ap.add_argument("--model", default=None)
    ap.add_argument("--out", default="results")
    ap.add_argument("--tag", default="")
    a = ap.parse_args(argv)

    prof = dict(PROFILES[a.profile])
    if a.chains:
        prof["chains"] = a.chains.split(",")
    if a.lengths:
        prof["lengths"] = [int(v) for v in a.lengths.split(",")]
    if a.runs:
        prof["runs"] = a.runs
    if a.model:
        prof["model"] = a.model
    method_names = a.methods.split(",")

    from .backend import CPUBackend, GPUBackend

    cpu_be = CPUBackend()
    be = cpu_be
    if a.profile != "cpu":
        be = GPUBackend()
    env = collect_env(be, cpu_be)
    log("env:", json.dumps(env))
    created = dt.datetime.now(dt.timezone.utc)
    gpu_slug = env["gpu"].split("(")[0].strip().replace(" ", "-").replace("NVIDIA-", "") if be.kind == "gpu" else "cpu"
    run_id = f"{created:%Y%m%dT%H%M%SZ}_{gpu_slug}_{a.profile}{('_' + a.tag) if a.tag else ''}"
    res = dict(schema_version=SCHEMA_VERSION, run_id=run_id, created_utc=created.isoformat(), profile=a.profile,
               env=env, config=dict(prof, methods=method_names, item_bytes=16, codec_block_shift=codec.BLOCK_SHIFT,
                                    naive_max_length=NAIVE_MAX_LENGTH),
               states=[], compression=[], correctness=[], records=[], skipped=[])
    out_dir = Path(a.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    def save():
        from . import report

        report.annotate(res)
        p = out_dir / f"{run_id}.json"
        p.write_text(json.dumps(res, indent=1))
        shutil.copy(p, out_dir / "latest.json")
        return p

    for kind in a.states.split(","):
        log(f"=== state: {kind}")
        x, info, rebuild, model = build_state(kind, prof, be)
        n_items = x.size // 16
        info.update(kind=kind, bytes=int(x.size), n_items=int(n_items))
        log(f"state {kind}: {x.size / 2**20:.1f} MiB, {info}")
        res["states"].append(info)
        base = dict(state_kind=kind, model=info["model"], state_bytes=int(x.size), state_dtype=info.get("dtype"),
                    gpu=env["gpu"], backend=be.kind)

        t = time.perf_counter()
        comp = codec.encode(x)
        log(f"encoded in {time.perf_counter() - t:.1f}s: ratio {x.size / comp.nbytes:.4f}, {comp.n_exc} exceptions")
        res["compression"] += codec.report(x, comp, kind)

        # ------------------------------------------------ correctness
        honest = M.Honest(be, x)
        cres = dict(state_kind=kind, checks=[])
        chain_list = [resolve_chains(c, be) for c in prof["chains"]]
        ok_all = True
        for C, L in [(1, 0), (257, 1), (257, 64), (chain_list[0], 16), (chain_list[-1], 32)]:
            for nonce in (secrets.randbits(64), secrets.randbits(64)):
                y_ref, _ = ref.challenge(x, nonce, C, L)
                honest.prepare()
                y = honest.answer(nonce, C, L)
                y_cpu = cpu_be.challenge("raw", [x.ctypes.data, n_items], nonce, C, L)
                ok = y == y_ref == y_cpu
                ok_all &= ok
                cres["checks"].append(dict(what="honest_vs_numpy_reference_and_cpu_build", chains=C, chain_length=L,
                                           nonce=f"{nonce:016x}", y=f"{y:016x}", ok=bool(ok)))
        # GPU bulk decode must reproduce the state byte for byte.
        cm = M.CompBulk(be, comp)
        be.decompress(cm.args, n_items, cm.d.addr)
        be.sync()
        dec_ok = bool(np.array_equal(be.download(cm.d), x))
        cm.close()
        cres["checks"].append(dict(what="gpu_bulk_decode_equals_state", ok=dec_ok))
        log(f"correctness honest vs reference: {'OK' if ok_all else 'FAIL'}; decode {'OK' if dec_ok else 'FAIL'}")
        res["correctness"].append(cres)
        if not ok_all:
            res["skipped"].append(dict(state_kind=kind, method="*", reason="honest GPU != reference; nothing timed"))
            save()
            continue

        checked_ok = set()

        def check(m, C):
            key = (id(m), C, m.stride)
            if key in checked_ok:
                return True
            for nonce in (secrets.randbits(64), secrets.randbits(64), secrets.randbits(64)):
                m.prepare()
                y = m.answer(nonce, C, 16)
                honest.prepare()
                if y != honest.answer(nonce, C, 16):
                    return False
            checked_ok.add(key)
            return True

        def run_point(m, C, L, extra=None):
            if m.name != "honest" and not check(m, C):
                res["skipped"].append(dict(base, method=m.name, chains=C, chain_length=L,
                                           reason="answer differs from honest y; not a valid cheat, not timed"))
                log(f"  {m.name} C={C}: WRONG ANSWER, skipped")
                return
            st, ok, checked = time_method(m, honest, C, L, prof)
            freed = x.size - m.resident
            rec = dict(base, method=m.name, family=m.family, variant=m.variant, chains=C, chain_length=L,
                       stride=m.stride, honest_fraction=m.honest_fraction, timing_ms=st, y_matches_honest=bool(ok),
                       n_checked=checked if m.name != "honest" else None,
                       gpu_mem_resident_bytes=int(m.resident), gpu_mem_freed_bytes=int(freed),
                       gpu_mem_freed_fraction=freed / x.size,
                       gpu_mem_needed_during_challenge_bytes=int(m.resident + m.challenge_extra),
                       notes=m.notes + (" CPU mode: timings are not meaningful." if be.kind == "cpu" else ""),
                       **(extra or {}))
            res["records"].append(rec)
            log(f"  {m.name:18s} C={C:<7d} L={L:<5d} s={m.stride:<2d} p={m.honest_fraction} "
                f"median {st['median']:9.3f} ms  p5 {st['p5']:9.3f}  p95 {st['p95']:9.3f}  ok={ok} n={st['n']}")

        # ------------------------------------------------ sweep over chain length
        for name in method_names:
            if name in GPU_ONLY and be.kind != "gpu":
                res["skipped"].append(dict(base, method=name, reason="GPU-only method; CPU mode"))
                continue
            try:
                m = honest if name == "honest" else make_method(name, be, cpu_be, x, comp, rebuild)
            except Exception as e:
                res["skipped"].append(dict(base, method=name, reason=f"setup failed: {e!r}"))
                log(f"  {name}: setup failed {e!r}")
                continue
            for C in chain_list:
                for L in prof["lengths"]:
                    if name == "offload_naive" and L > NAIVE_MAX_LENGTH:
                        continue
                    run_point(m, C, L)
            if m is not honest:
                m.close()
            gc.collect()
            save()

        # ------------------------------------------------ partial cheating curve
        if not a.no_partial:
            L = prof["partial_length"]

            def strides(C):  # one chain per warp only makes sense if every chain still gets a resident warp
                return [1, 32] if be.kind == "gpu" and C * 32 <= be.sm_count * be.max_threads_per_sm else [1]

            for C in chain_list:
                if 32 in strides(C):
                    run_point(honest_stride32(be, honest), C, L)
            for fam in ("partial_offload", "partial_compress"):
                for frac in prof["fractions"]:
                    m = make_method(fam, be, cpu_be, x, comp, rebuild, honest_fraction=frac)
                    for C in chain_list:
                        for s in strides(C):
                            m.stride = s
                            run_point(m, C, L)
                    m.close()
                    save()

        # ------------------------------------------------ recompute (KV only)
        if rebuild is not None and not a.no_recompute:
            m = make_method("recompute", be, cpu_be, x, comp, rebuild)
            old = dict(prof)
            prof.update(runs=5, warmup=1)
            run_point(m, chain_list[0], prof["partial_length"])
            prof.update(old)
        honest.close()
        del model
        gc.collect()
        save()

    p = save()
    log("wrote", p)
    try:
        from . import report

        for f in report.plots(res, out_dir):
            log("plot", f)
    except Exception as e:
        log("plotting failed:", repr(e))


def honest_stride32(be, honest):
    """Honest kernel with one chain per warp: the reference point for the stride-32 partial curve."""
    m = M.Method(be)
    m.name, m.family, m.variant, m.stride = "honest", "honest", "gpu-resident, one chain per warp", 32
    m.notes = "honest kernel with one chain per warp (reference for stride-32 cheats)"
    m.resident = honest.resident
    m.answer = lambda nonce, C, L: be.challenge("raw", [honest.x.addr, honest.n], nonce, C, L, 32)
    return m


if __name__ == "__main__":
    main()
