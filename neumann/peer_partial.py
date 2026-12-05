"""Partial offload to a second GPU over NVLink (the "nearby capacity" attack); never publishes latest.json.

GPU 0 keeps the first (1 - s) of the masked lines and GPU 1 keeps the last s. GPU 0 answers with the same split
kernel as host offload, but the tail pointer is GPU 1 memory (peer access over NVLink) instead of pinned host RAM.

Two cases, both measured on the same pair of GPUs:
  idle  GPU 1 runs nothing during the timed challenge (an undeclared or unchallenged GPU lends memory).
  busy  GPU 1 is challenged at the same moment, on its own copy of the state with its own nonce, as the protocol's
        simultaneous nonces require. GPU 1 must meet its own deadline too, so its kernel time is recorded.

Every timed run starts after >= 20 ms of untimed honest work on both GPUs (same rule as the main benchmark), so the
lending GPU is warm even in the idle case. Cheater runs alternate with honest runs on the same nonce.

    python -m neumann.peer_partial --profile cpu --quick --states kv --shares 0,0.5,1   # CPU check, one "device"
"""

import argparse
import contextlib
import datetime as dt
import gc
import hashlib
import json
import random
import secrets
import time
from pathlib import Path

import numpy as np

from . import bench, methods, ref
from .backend import CPUBackend, GPUBackend
from .masked_partial import host_info, host_probe, save_result, utc_now

PEER_NONCE = 0x9E3779B97F4A7C15  # GPU 1's nonce = GPU 0's nonce XOR this (each machine gets its own nonce)
STRIDE = 4  # four lanes per 64-byte line: the fastest layout in every earlier partial-offload case


class Peer:
    """The second device. On CPU there is one address space, so the "peer" is just another buffer."""

    def __init__(self, main):
        self.main = main
        self.kind = main.kind
        self.info = {}
        if main.kind != "gpu":
            self.be = main
            return
        cp = main.cp
        count = cp.cuda.runtime.getDeviceCount()
        if count < 2:
            raise RuntimeError("peer offload needs two GPUs")
        if not cp.cuda.runtime.deviceCanAccessPeer(0, 1):
            raise RuntimeError("GPU 0 cannot read GPU 1 memory (no peer access)")
        with cp.cuda.Device(0):
            try:
                cp.cuda.runtime.deviceEnablePeerAccess(1)
            except cp.cuda.runtime.CUDARuntimeError as error:
                if "AlreadyEnabled" not in str(error) and "704" not in str(error):
                    raise
        with cp.cuda.Device(1):
            self.be = GPUBackend(main.item_bytes)
            name = cp.cuda.runtime.getDeviceProperties(1)["name"]
        uuids = (bench._run(["nvidia-smi", "--query-gpu=uuid", "--format=csv,noheader"]) or "").split()
        self.info = dict(device_count=count, peer_access=True,
                         peer_name=name.decode() if isinstance(name, bytes) else name,
                         gpu_uuids=uuids, peer_uuid=uuids[1] if len(uuids) > 1 else None)

    def ctx(self):
        if self.kind == "gpu":
            return self.main.cp.cuda.Device(1)
        return contextlib.nullcontext()

    def copy_probe(self, size_mib=1024, repeats=5):
        """Bulk GPU1 -> GPU0 copy speed (GB/s, median), to compare with the host link."""
        if self.kind != "gpu":
            return {}
        cp = self.main.cp
        nbytes = size_mib << 20
        with self.ctx():
            source = cp.ones(nbytes, dtype=cp.uint8)
        target = cp.empty(nbytes, dtype=cp.uint8)
        speeds = []
        for _ in range(repeats):
            start, stop = cp.cuda.Event(), cp.cuda.Event()
            start.record()
            cp.cuda.runtime.memcpyPeer(target.data.ptr, 0, source.data.ptr, 1, nbytes)
            stop.record()
            stop.synchronize()
            speeds.append(nbytes / (cp.cuda.get_elapsed_time(start, stop) / 1e3) / 1e9)
        del source, target
        return dict(peer_copy_GBps=float(np.median(speeds)), size_mib=size_mib)


class PeerChallenge:
    """GPU 1's own honest challenge on its own copy of the masked state."""

    def __init__(self, peer, masked):
        self.peer = peer
        self.n = masked.size // peer.be.item_bytes
        with peer.ctx():
            self.x = peer.be.device(masked.nbytes)
            peer.be.upload(self.x, masked)
            if peer.kind == "gpu":
                cp = peer.main.cp
                self.start, self.stop = cp.cuda.Event(), cp.cuda.Event()
        self.y = None
        self.t0 = None

    def prepare(self):
        with self.peer.ctx():
            self.peer.be.prepare()

    def launch(self, nonce, chains, length):
        nonce ^= PEER_NONCE
        if self.peer.kind != "gpu":
            self.t0 = time.perf_counter_ns()
            self.y = self.peer.be.challenge("raw", [self.x.addr, self.n], nonce, chains, length)
            self.ms = (time.perf_counter_ns() - self.t0) / 1e6
            return
        with self.peer.ctx():
            self.start.record()
            self.peer.be.launch("raw", [self.x.addr, self.n], nonce, chains, length, STRIDE)
            self.stop.record()

    def finish(self):
        """GPU 1's answer and its kernel time (CUDA events on GPU 1; host wall clock on CPU)."""
        if self.peer.kind != "gpu":
            return self.y, self.ms
        with self.peer.ctx():
            y = self.peer.be.result()
            return y, float(self.peer.main.cp.cuda.get_elapsed_time(self.start, self.stop))

    def close(self):
        self.x.close()


class WithPeer(methods.Method):
    """GPU 0 runs `inner` (honest or cheat); in busy mode GPU 1 runs its own challenge at the same moment."""

    def __init__(self, inner, peer_challenge, busy):
        super().__init__(inner.be)
        self.inner, self.peer_challenge, self.busy = inner, peer_challenge, busy
        self.name, self.family, self.variant = inner.name, inner.family, inner.variant
        self.stride, self.reader, self.args = inner.stride, inner.reader, inner.args
        self.mask_rounds, self.honest_fraction = inner.mask_rounds, inner.honest_fraction
        self.resident, self.extra = inner.resident, dict(inner.extra, peer_mode="busy" if busy else "idle")

    def prepare(self):
        self.be.prepare()
        if self.busy:
            self.peer_challenge.prepare()

    def answer(self, nonce, chains, length):
        if self.busy:
            self.peer_challenge.launch(nonce, chains, length)
        return self.be.challenge(self.reader, self.args, nonce, chains, length, self.stride)

    def after(self):
        """Collect GPU 1's answer outside GPU 0's timed region."""
        return self.peer_challenge.finish() if self.busy else (None, None)


class PeerPartialOffload(methods.Method):
    name, family, variant = "peer_offload", "partial", "peer-gpu"

    def __init__(self, be, peer, masked, share, rounds):
        super().__init__(be)
        ib = be.item_bytes
        n = masked.size // ib
        nd = int(round(n * (1 - share)))
        self.n, self.nd, self.stride = n, nd, STRIDE
        self.honest_fraction, self.mask_rounds = 1 - share, rounds
        self.d = self._buf(be.device(max(ib * nd, 16)))
        be.upload(self.d, masked[: ib * nd])
        with peer.ctx():
            self.p = self._buf(peer.be.device(max(ib * (n - nd), 16)))
            peer.be.upload(self.p, masked[ib * nd:])
        self.resident = ib * nd
        self.extra = dict(host_fraction=share, peer_fraction=share, pre_masked_host=bool(rounds))
        self.notes = (f"last {share:.4%} of lines in GPU 1 memory read over NVLink (peer access); "
                      f"both portions already masked (R={rounds})")
        self.reader, self.args = "split", [self.d.addr, self.p.addr, nd, n]


def rewarm(warm, chains, length, milliseconds):
    if not milliseconds:
        return
    until = time.perf_counter() + milliseconds / 1e3
    while True:
        warm.prepare()
        warm.answer(secrets.randbits(64), chains, length)
        warm.after()
        if time.perf_counter() >= until:
            break


def time_pair(method, honest, warm, chains, length, runs, max_seconds, profile, backend, self_warm=False):
    """Like bench.time_method, plus GPU 1's answer and kernel time for every timed run.

    self_warm: the cheater's rewarm runs the cheater itself (so its NVLink path and peer translations are warm,
    as a cheater could arrange with background peer reads); honest runs are still rewarmed by honest work."""
    for _ in range(profile["warmup"]):
        method.prepare()
        method.answer(secrets.randbits(64), chains, length)
        method.after()
    rewarm_ms = bench.REWARM_MS if backend.kind == "gpu" else 0
    samples, spent = [], 0.0
    is_honest = method is honest
    gc.collect()
    gc.disable()
    try:
        for index in range(runs):
            nonce = secrets.randbits(64)
            order = [method] if is_honest else ([method, honest] if index % 2 == 0 else [honest, method])
            out = {}
            for who in order:
                rewarm(who if self_warm and who is method else warm, chains, length, rewarm_ms)
                y, t = bench._timed(who, nonce, chains, length)
                peer_y, peer_ms = who.after()
                out[id(who)] = (y, t, peer_y, peer_ms)
            y, t, peer_y, peer_ms = out[id(method)]
            sample = dict(nonce=f"{nonce:016x}", answer=f"{y:016x}", response_ms=t, peer_ms=peer_ms,
                          peer_answer=None if peer_y is None else f"{peer_y:016x}")
            spent += t / 1e3
            if not is_honest:
                hy, ht, hpy, hpm = out[id(honest)]
                if y != hy:
                    raise ValueError("timed answer differs from paired honest answer")
                if peer_y is not None and hpy is not None and peer_y != hpy:
                    raise ValueError("GPU 1's answer differs between the cheat and honest runs")
                sample.update(paired_honest_ms=ht, paired_honest_answer=f"{hy:016x}", paired_difference_ms=t - ht,
                              paired_answer_matches=True, paired_honest_peer_ms=hpm)
                spent += ht / 1e3
            samples.append(sample)
            if index + 1 >= 5 and spent > max_seconds:
                break
    finally:
        gc.enable()
    return samples


def summarize(values):
    values = [value for value in values if value is not None]
    return bench.stats(values) if values else None


def validate(method, honest_plain, masked, chains, length, peer_challenge=None):
    checks = []
    for index in range(3):
        nonce = secrets.randbits(64)
        method.prepare()
        answer = method.answer(nonce, chains, length)
        peer_answer, _ = method.after()
        honest_plain.prepare()
        expected = honest_plain.answer(nonce, chains, length)
        check = dict(nonce=f"{nonce:016x}", answer=f"{answer:016x}", honest_answer=f"{expected:016x}",
                     ok=answer == expected)
        if peer_answer is not None:
            # GPU 1 holds the same masked bytes, so its answer must equal GPU 0's honest answer for GPU 1's nonce.
            honest_plain.prepare()
            peer_expected = honest_plain.answer(nonce ^ PEER_NONCE, chains, length)
            check.update(peer_answer=f"{peer_answer:016x}", peer_expected=f"{peer_expected:016x}",
                         peer_ok=peer_answer == peer_expected)
            if peer_answer != peer_expected:
                raise ValueError("GPU 1's answer differs from honest")
        checks.append(check)
        if answer != expected:
            raise ValueError(f"{method.name} differs from honest before timing")
        if index == 0:
            reference, _ = ref.challenge(masked, nonce, 257, 32, method.be.item_bytes)
            method.prepare()
            small = method.answer(nonce, 257, 32)
            method.after()
            checks.append(dict(what="vs_numpy", nonce=f"{nonce:016x}", chains=257, chain_length=32,
                               ok=small == reference))
            if small != reference:
                raise ValueError(f"{method.name} differs from NumPy")
    return checks


def make_record(method, samples, kind, info, chains, length, env, backend, peer):
    times = [sample["response_ms"] for sample in samples]
    paired = [sample.get("paired_honest_ms") for sample in samples]
    record = dict(
        state_kind=kind, model=info["model"], state_bytes=info["bytes"], source_state_sha256=info["sha256"],
        gpu=env["gpu"], gpu_uuid=env.get("gpu_uuid"), peer_gpu=peer.info.get("peer_name"),
        backend=backend.kind, item_bytes=backend.item_bytes, method=method.name, family=method.family,
        variant=method.variant, chains=chains, chain_length=length, stride=method.stride,
        regime=bench.regime(chains, backend), honest_fraction=method.honest_fraction,
        mask_rounds=method.mask_rounds, timing_ms=bench.stats(times), honest_paired_ms=summarize(paired),
        peer_ms=summarize([sample["peer_ms"] for sample in samples]),
        honest_paired_peer_ms=summarize([sample.get("paired_honest_peer_ms") for sample in samples]),
        samples=samples, y_matches_honest=True, gpu_mem_resident_bytes=int(method.resident),
        gpu_mem_freed_fraction=(info["bytes"] - method.resident) / info["bytes"],
        gpu_state_after=bench.gpu_snapshot() if backend.kind == "gpu" else None, notes=method.notes,
        warm=getattr(method, "warm", "honest"), **method.extra)
    return record


def run_state(kind, profile, backend, cpu_backend, peer, env, arguments, result, path):
    state, info, _, model = bench.build_state(kind, profile, backend)
    del model
    gc.collect()
    if backend.kind == "gpu":
        import torch

        torch.cuda.empty_cache()
    info.update(kind=kind, bytes=int(state.size), sha256=hashlib.sha256(memoryview(state)).hexdigest())
    result["states"].append(info)
    rounds = arguments.mask_rounds
    masked = state.copy()
    if rounds:
        cpu_backend.mask_apply(masked.ctypes.data, masked.size // 4, profile["mask_seed"], rounds)
    honest = methods.Honest(backend, state, profile["mask_seed"], rounds)
    honest.stride = STRIDE
    peer_challenge = PeerChallenge(peer, masked)
    try:
        if backend.kind == "gpu":
            sample = honest.x._keep[: 1 << 20].get()
            assert np.array_equal(sample, masked[: 1 << 20])
        honests = {mode: WithPeer(honest, peer_challenge, mode == "busy") for mode in ("idle", "busy")}
        warm = honests["busy"]  # rewarm keeps both GPUs at working clocks before every timed run
        for chains_spec in arguments.chains:
            chains = bench.resolve_chains(chains_spec, backend)
            for mode, baseline in honests.items():
                checks = validate(baseline, honest, masked, chains, arguments.length)
                result["correctness"].append(dict(state_kind=kind, method="honest", peer_mode=mode, chains=chains,
                                                  checks=checks))
                started = utc_now()
                samples = time_pair(baseline, baseline, warm, chains, arguments.length, arguments.honest_runs,
                                    profile["honest_max_seconds"], profile, backend)
                record = make_record(baseline, samples, kind, info, chains, arguments.length, env, backend, peer)
                record.update(t_start_utc=started, t_end_utc=utc_now(), order_index=len(result["records"]))
                result["records"].append(record)
                bench.log(kind, "honest", mode, "C", chains, "p99", record["timing_ms"]["p99"],
                          "peer p99", (record["peer_ms"] or {}).get("p99"))
                save_result(result, path)
            shares = list(arguments.shares)
            random.Random(f"{arguments.shuffle_seed}-{kind}-{chains}").shuffle(shares)
            result["share_order"].append(dict(state_kind=kind, chains=chains, shares=shares))
            for share in shares:
                attack = PeerPartialOffload(backend, peer, masked, share, rounds)
                try:
                    modes = list(honests)
                    random.Random(f"{arguments.shuffle_seed}-{kind}-{chains}-{share}").shuffle(modes)
                    for mode in modes:
                        cheat = WithPeer(attack, peer_challenge, mode == "busy")
                        cheat.warm = arguments.warm
                        checks = validate(cheat, honest, masked, chains, arguments.length)
                        result["correctness"].append(dict(state_kind=kind, method=cheat.name, peer_mode=mode,
                                                          peer_fraction=share, chains=chains, checks=checks))
                        started = utc_now()
                        samples = time_pair(cheat, honests[mode], warm, chains, arguments.length, arguments.runs,
                                            profile["max_seconds"], profile, backend,
                                            self_warm=arguments.warm == "self")
                        record = make_record(cheat, samples, kind, info, chains, arguments.length, env, backend,
                                             peer)
                        record.update(t_start_utc=started, t_end_utc=utc_now(), order_index=len(result["records"]))
                        result["records"].append(record)
                        bench.log(kind, "peer", mode, "C", chains, "share", share, "p95",
                                  record["timing_ms"]["p95"], "peer p95", (record["peer_ms"] or {}).get("p95"))
                        save_result(result, path)
                finally:
                    attack.close()
    finally:
        peer_challenge.close()
        honest.close()
        del masked
        if backend.kind == "gpu":
            backend.cp.get_default_memory_pool().free_all_blocks()
            with peer.ctx():
                backend.cp.get_default_memory_pool().free_all_blocks()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--profile", choices=list(bench.PROFILES), default="h100")
    parser.add_argument("--states", default="kv")
    parser.add_argument("--shares", default="0,0.005,0.01,0.02,0.03,0.04,0.05,0.075,0.1,0.125,0.15,0.175,0.2,0.25,0.3,0.5,1")
    parser.add_argument("--mask-rounds", type=int, default=1)
    parser.add_argument("--chains", default="fill,warps")
    parser.add_argument("--length", type=int, default=256)
    parser.add_argument("--runs", type=int, default=100)
    parser.add_argument("--honest-runs", type=int, default=200)
    parser.add_argument("--shuffle-seed", default="0")
    parser.add_argument("--warm", choices=["honest", "self"], default="honest",
                        help="what runs right before each timed cheat: honest work (default) or the cheat itself")
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--out", default="results/peer-partial")
    arguments = parser.parse_args(argv)
    arguments.shares = [float(value) for value in arguments.shares.split(",")]
    arguments.chains = arguments.chains.split(",")
    if any(not 0 <= share <= 1 for share in arguments.shares):
        parser.error("shares must be in [0, 1]")
    profile = dict(bench.PROFILES[arguments.profile])
    if arguments.quick:
        profile.update(bench.QUICK, kv_seqs=max(2, profile["kv_seqs"] // 3))
        arguments.runs, arguments.honest_runs = min(arguments.runs, 10), min(arguments.honest_runs, 20)
    profile.update(runs=arguments.runs, honest_runs=arguments.honest_runs, max_seconds=30.0,
                   honest_max_seconds=30.0, peer_shares=arguments.shares, chains=arguments.chains,
                   length=arguments.length, mask_rounds=arguments.mask_rounds, stride=STRIDE,
                   shuffle_seed=arguments.shuffle_seed, warm=arguments.warm)
    cpu_backend = CPUBackend(profile["item_bytes"])
    backend = cpu_backend if arguments.profile == "cpu" else GPUBackend(profile["item_bytes"])
    peer = Peer(backend)
    env = bench.collect_env(backend, cpu_backend)
    env["host"] = host_info()
    env["peer"] = peer.info
    bench.log("env", json.dumps({key: value for key, value in env.items() if key != "kernels"}))
    created = dt.datetime.now(dt.timezone.utc)
    run_id = f"{created:%Y%m%dT%H%M%S%fZ}_{arguments.profile}_peer-partial_{arguments.states.replace(',', '-')}"
    result = dict(schema_version=bench.SCHEMA_VERSION, run_id=run_id, created_utc=created.isoformat(),
                  profile=arguments.profile, quick=arguments.quick, experiment="peer-partial",
                  source_policy="same GPU pair, no latest publication", run_status="running", env=env,
                  config=profile, states=[], records=[], correctness=[], errors=[], share_order=[],
                  host_probes=[host_probe(backend, "start")], peer_probes=[peer.copy_probe()])
    directory = Path(arguments.out)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{run_id}.json"
    try:
        for kind in arguments.states.split(","):
            run_state(kind, profile, backend, cpu_backend, peer, env, arguments, result, path)
        result["peer_probes"].append(peer.copy_probe())
        result["run_status"] = "completed"
    except Exception as error:
        result["run_status"] = "failed"
        result["errors"].append(dict(error=repr(error)))
        raise
    finally:
        save_result(result, path)
    bench.log("wrote", path)


if __name__ == "__main__":
    main()
