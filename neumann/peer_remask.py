"""Same-pair test of unique masks and genuinely shared peer storage.

Each attack borrows the lender's existing full copy, rather than allocating another tail.
Cases: same = identical masked copies; different = distinct masks translated per read;
raw = a shared raw copy, with each GPU regenerating its own mask. The raw lender also
cheats and must meet a deadline established by an independently stored honest copy.
All honest copies kept for correctness are explicitly excluded from logical attack storage.
This targeted study never writes latest.json.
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
from .masked_partial import host_info, save_result, utc_now
from .peer_partial import Peer, STRIDE

CASE_NAMES = ("same", "different", "raw")
SOURCE_SEED_XOR = 0xA53C9E71


class SharedBorrower(methods.Method):
    """The peer pointer aliases an existing full donor allocation; owns only its prefix."""

    name, family, variant = "peer_shared", "partial", "shared-peer"

    def __init__(self, backend, target_masked, donor, share, source_seed, source_rounds,
                 target_seed, target_rounds, case):
        super().__init__(backend)
        n = target_masked.size // backend.item_bytes
        local = int(round(n * (1 - share)))
        self.stride = STRIDE
        self.d = self._buf(backend.device(max(local * backend.item_bytes, 16)))
        backend.upload(self.d, target_masked[:local * backend.item_bytes])
        peer_tail = donor.addr + local * backend.item_bytes
        if case == "same":
            self.reader, self.args = "split", [self.d.addr, peer_tail, local, n]
        else:
            self.reader = "split_remask"
            self.args = [self.d.addr, peer_tail, local, n, source_seed, source_rounds,
                         target_seed, target_rounds]
        self.resident = local * backend.item_bytes
        self.mask_rounds = target_rounds
        self.honest_fraction = local / n
        self.logical_peer_bytes = donor.nbytes
        self.actual_share = 1 - local / n
        self.notes = "peer tail aliases the lender's existing full-state allocation; no extra tail copy"


class RawLender(methods.Method):
    """Answer the lender's masked challenge from its one raw shared copy."""

    name, family, variant = "raw_lender", "mask", "shared-raw"

    def __init__(self, backend, raw, seed, rounds):
        super().__init__(backend)
        self.x = self._buf(backend.device(raw.nbytes))
        backend.upload(self.x, raw)
        self.stride, self.resident, self.mask_rounds = STRIDE, raw.nbytes, rounds
        self.reader = "split_remask"
        self.args = [self.x.addr, self.x.addr, 0, raw.size // backend.item_bytes, 0, 0, seed, rounds]


class PairTimer:
    """One host clock, independent nonces and async pinned readback for both devices.

Launches are sequential host submissions, with alternating order. Ready times are
observed by polling completion events after each device's kernel and D2H copy; they
include launch skew, copy, context switches and polling overhead. CUDA kernel times
are diagnostics only, never mixed with host deadlines.
"""

    def __init__(self, backend, peer):
        self.backend, self.peer = backend, peer
        self.backends = (backend, peer.be)
        self.contexts = (lambda: contextlib.nullcontext(), peer.ctx)
        self.events = []
        if backend.kind == "gpu":
            for ctx in self.contexts:
                with ctx():
                    self.events.append(tuple(backend.cp.cuda.Event() for _ in range(3)))

    def measure(self, pair, nonces, chains, length, first=0):
        for index, method in enumerate(pair):
            if method is not None:
                with self.contexts[index]():
                    method.prepare()
        order = [first, 1 - first]
        ready, launch_ms, answers, kernels = [None, None], [None, None], [None, None], [None, None]
        start = time.perf_counter_ns()
        pending = []
        for index in order:
            method = pair[index]
            if method is None:
                continue
            launch_ms[index] = (time.perf_counter_ns() - start) / 1e6
            with self.contexts[index]():
                backend = self.backends[index]
                if backend.kind == "cpu":
                    answers[index] = method.answer(nonces[index], chains, length)
                    ready[index] = (time.perf_counter_ns() - start) / 1e6
                else:
                    begin, end, done = self.events[index]
                    begin.record()
                    backend.launch(method.reader, method.args, nonces[index], chains, length, method.stride)
                    end.record()
                    stream = backend.cp.cuda.get_current_stream()
                    backend.cp.cuda.runtime.memcpyAsync(backend.y_host.ctypes.data, backend.y.data.ptr, 8, 2,
                                                        stream.ptr)
                    done.record()
                    pending.append(index)
        while pending:
            for index in list(pending):
                with self.contexts[index]():
                    if self.events[index][2].done:
                        ready[index] = (time.perf_counter_ns() - start) / 1e6
                        answers[index] = int(self.backends[index].y_host[0])
                        pending.remove(index)
        # Diagnostics must not delay observation of the other device's response.
        if self.backend.kind == "gpu":
            for index in order:
                if pair[index] is not None:
                    with self.contexts[index]():
                        kernels[index] = float(self.backend.cp.cuda.get_elapsed_time(*self.events[index][:2]))
        return dict(nonces=[f"{nonce:016x}" for nonce in nonces],
                    answers=[None if answer is None else f"{answer:016x}" for answer in answers],
                    response_ms=ready[0], peer_response_ms=ready[1], kernel_ms=kernels,
                    launch_ms=launch_ms, first_device=first)


def rewarm(timer, pair, chains, length, milliseconds):
    if not milliseconds:
        return
    until = time.perf_counter() + milliseconds / 1e3
    while True:
        timer.measure(pair, (secrets.randbits(64), secrets.randbits(64)), chains, length)
        if time.perf_counter() >= until:
            return


def sample_pairs(timer, attack, honest, warm, chains, length, runs, warm_ms, self_warm):
    samples = []
    is_honest = attack is honest
    gc.collect()
    gc.disable()
    try:
        for index in range(runs):
            nonces = (secrets.randbits(64), secrets.randbits(64))
            order = [attack] if is_honest else ([attack, honest] if index % 2 == 0 else [honest, attack])
            captured = {}
            for pair in order:
                rewarm(timer, pair if self_warm and pair is attack else warm, chains, length, warm_ms)
                captured[id(pair)] = timer.measure(pair, nonces, chains, length, first=index % 2)
            sample = captured[id(attack)]
            if not is_honest:
                reference = captured[id(honest)]
                if sample["answers"] != reference["answers"]:
                    raise ValueError("a timed answer differs from its paired honest answer")
                sample.update(paired_honest_ms=reference["response_ms"],
                              paired_honest_peer_ms=reference["peer_response_ms"],
                              paired_honest_answers=reference["answers"],
                              paired_honest_nonces=reference["nonces"],
                              paired_answer_matches=True)
            samples.append(sample)
    finally:
        gc.enable()
    return samples


def validate_pair(timer, pair, expected_states, chains=257, length=32):
    nonces = (secrets.randbits(64), secrets.randbits(64))
    measured = timer.measure(pair, nonces, chains, length)
    expected = [None if state is None else f"{ref.challenge(state, nonce, chains, length, 64)[0]:016x}"
                for state, nonce in zip(expected_states, nonces)]
    if measured["answers"] != expected:
        raise ValueError("pair differs from independent NumPy reference")
    return dict(nonces=measured["nonces"], answers=measured["answers"], expected=expected, ok=True)


def record(samples, method, kind, info, case, rounds, chains, regime, length, mode, warm, share=None):
    item = dict(method=method, state_kind=kind, source_state_sha256=info["sha256"], state_bytes=info["bytes"],
                case=case, mask_rounds=rounds, chains=chains, regime=regime, chain_length=length,
                peer_mode=mode, warm=warm, peer_fraction=share, samples=samples,
                timing_ms=bench.stats([sample["response_ms"] for sample in samples]),
                peer_ms=bench.stats([sample["peer_response_ms"] for sample in samples]) if mode == "busy" else None,
                y_matches_honest=True)
    if share is not None:
        saved = round(info["bytes"] * share)
        item.update(gpu0_logical_state_bytes=info["bytes"] - saved, gpu1_logical_state_bytes=info["bytes"],
                    logical_state_bytes_saved=saved, pair_state_fraction_saved=share / 2,
                    memory_accounting="persistent attack state only; honest oracle copies and scratch excluded",
                    extra_peer_tail_bytes=0)
    return item


def run_state(kind, profile, backend, cpu, peer, arguments, result, path):
    state, info, _, model = bench.build_state(kind, profile, backend)
    del model
    gc.collect()
    if backend.kind == "gpu":
        import torch
        torch.cuda.empty_cache()
    info.update(kind=kind, bytes=int(state.size), sha256=hashlib.sha256(memoryview(state)).hexdigest())
    result["states"].append(info)
    timer = PairTimer(backend, peer)
    for rounds in arguments.rounds:
        target_seed = profile["mask_seed"]
        target = ref.apply_mask(state, target_seed, rounds) if rounds else state
        honest0 = methods.Honest(backend, state, target_seed, rounds)
        honest0.stride = STRIDE
        if backend.kind == "gpu" and rounds > 0:
            words = state.size // 4
            throughput = []
            for _ in range(5):
                backend.sync()
                started = time.perf_counter_ns()
                backend.mask_stream(honest0.x.addr, words, target_seed, rounds)
                throughput.append((time.perf_counter_ns() - started) / 1e6)
            speed = state.size / np.median(throughput) / 1e6
            result["mask_stream"].append(dict(state_kind=kind, mask_rounds=rounds, timing_ms=throughput,
                                               stream_GBps=float(speed), vs_theoretical_hbm=float(
                                                   speed / backend.theoretical_bw_GBps())))
        try:
            for case in arguments.cases:
                source_seed = target_seed if case == "same" else target_seed ^ SOURCE_SEED_XOR
                source = ref.apply_mask(state, source_seed, rounds) if rounds else state
                with peer.ctx():
                    honest1 = methods.Honest(peer.be, state, source_seed, rounds)
                    honest1.stride = STRIDE
                    raw_lender = RawLender(peer.be, state, source_seed, rounds) if case == "raw" else None
                donor = raw_lender.x if raw_lender else honest1.x
                source_rounds = 0 if raw_lender else rounds
                try:
                    for chain_spec in arguments.chains:
                        chains = bench.resolve_chains(chain_spec, backend)
                        regime = bench.regime(chains, backend) or str(chain_spec)
                        for length in arguments.lengths:
                            honest_pairs = {mode: (honest0, honest1 if mode == "busy" else None)
                                            for mode in arguments.modes}
                            # Keep both devices warm before isolated samples too; this favours lending.
                            warm_pair = (honest0, honest1)
                            warm_ms = arguments.rewarm_ms if backend.kind == "gpu" else 0
                            for mode, pair in honest_pairs.items():
                                check = validate_pair(timer, pair, (target, source if mode == "busy" else None))
                                result["correctness"].append(dict(case=case, rounds=rounds, mode=mode, **check))
                                samples = sample_pairs(timer, pair, pair, warm_pair, chains, length,
                                                       arguments.honest_runs, warm_ms, False)
                                result["records"].append(record(samples, "honest", kind, info, case, rounds, chains,
                                                                 regime, length, mode, "honest"))
                                save_result(result, path)
                            tasks = [(share, mode, warm) for share in arguments.shares
                                     for mode in arguments.modes for warm in arguments.warm]
                            random.Random(f"{arguments.shuffle_seed}-{case}-{rounds}-{chain_spec}-{length}").shuffle(tasks)
                            for share, mode, warm in tasks:
                                borrower = SharedBorrower(backend, target, donor, share, source_seed, source_rounds,
                                                          target_seed, rounds, case)
                                try:
                                    attack = (borrower, (raw_lender or honest1) if mode == "busy" else None)
                                    expected = (target, source if mode == "busy" else None)
                                    check = validate_pair(timer, attack, expected)
                                    result["correctness"].append(dict(case=case, rounds=rounds, mode=mode,
                                                                      share=share, **check))
                                    samples = sample_pairs(timer, attack, honest_pairs[mode], warm_pair, chains,
                                                           length, arguments.runs, warm_ms, warm == "self")
                                    result["records"].append(record(samples, "peer_shared", kind, info, case, rounds,
                                                                     chains, regime, length, mode, warm,
                                                                     borrower.actual_share))
                                    bench.log(kind, case, "R", rounds, regime, "L", length, mode, warm, "share", share,
                                              "p95", result["records"][-1]["timing_ms"]["p95"])
                                    save_result(result, path)
                                finally:
                                    borrower.close()
                finally:
                    with peer.ctx():
                        if raw_lender:
                            raw_lender.close()
                        honest1.close()
                        if backend.kind == "gpu":
                            backend.cp.get_default_memory_pool().free_all_blocks()
        finally:
            honest0.close()
            if backend.kind == "gpu":
                backend.cp.get_default_memory_pool().free_all_blocks()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--profile", choices=bench.PROFILES, default="h100")
    parser.add_argument("--states", default="kv")
    parser.add_argument("--cases", default="same,different,raw")
    parser.add_argument("--rounds", default="1")
    parser.add_argument("--chains", default="fill,warps")
    parser.add_argument("--lengths", default="256")
    parser.add_argument("--shares", default="0,0.01,0.05,0.1,0.2,0.5,1")
    parser.add_argument("--modes", default="idle,busy")
    parser.add_argument("--warm", default="self")
    parser.add_argument("--rewarm-ms", type=float, default=20)
    parser.add_argument("--runs", type=int, default=100)
    parser.add_argument("--honest-runs", type=int, default=200)
    parser.add_argument("--shuffle-seed", default="0")
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--out", default="results/peer-remask")
    args = parser.parse_args(argv)
    for name in ("states", "cases", "chains", "modes", "warm"):
        setattr(args, name, getattr(args, name).split(","))
    for name in ("rounds", "lengths"):
        setattr(args, name, [int(value) for value in getattr(args, name).split(",")])
    args.shares = [float(value) for value in args.shares.split(",")]
    if (not set(args.cases) <= set(CASE_NAMES) or not set(args.modes) <= {"idle", "busy"}
            or not set(args.warm) <= {"self", "honest"} or any(not 0 <= s <= 1 for s in args.shares)
            or min(args.rounds) < 0 or min(args.lengths) < 0 or min(args.runs, args.honest_runs) < 1):
        parser.error("invalid cases, modes, warming, shares, lengths, rounds or sample counts")
    profile = dict(bench.PROFILES[args.profile])
    if args.quick:
        profile.update(bench.QUICK, kv_seqs=max(2, profile["kv_seqs"] // 3))
        args.runs, args.honest_runs = min(args.runs, 10), min(args.honest_runs, 20)
    cpu = CPUBackend(64)
    backend = cpu if args.profile == "cpu" else GPUBackend(64)
    peer = Peer(backend)
    environment = bench.collect_env(backend, cpu)
    environment.update(peer=peer.info, host=host_info())
    run_id = f"{dt.datetime.now(dt.timezone.utc):%Y%m%dT%H%M%S%fZ}_{args.profile}_peer-remask"
    result = dict(schema_version=bench.SCHEMA_VERSION, experiment="peer-remask", run_id=run_id,
                  created_utc=utc_now(), quick=args.quick, profile=args.profile, env=environment,
                  config=dict(vars(args), mask_seed=profile["mask_seed"], source_seed_xor=SOURCE_SEED_XOR),
                  timing_policy="common host origin, independent nonces, async pinned readback, alternating launch order",
                  memory_policy="one shared donor copy; honest reference allocations excluded from logical attack state",
                  run_status="running", states=[], records=[], correctness=[], mask_stream=[], errors=[])
    path = Path(args.out) / f"{run_id}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        for kind in args.states:
            run_state(kind, profile, backend, cpu, peer, args, result, path)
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
