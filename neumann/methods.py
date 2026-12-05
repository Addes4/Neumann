"""The honest prover and every cheater. Each holds the state its own way and answers a nonce with y.

`resident` is the GPU memory that holds the state between challenges (what a cheater cannot use for secret
work). `challenge_extra` is GPU memory a method additionally needs while answering (bulk methods, recompute).
Memory freed = state bytes - resident. Single-kernel methods expose (reader, args) so the hybrid cheat can
run them on a subset of chains.
"""

import time

import numpy as np

from . import codec


class Method:
    name = family = variant = ""
    notes = ""
    stride = 1
    honest_fraction = None
    mask_rounds = 0
    reader = None  # single-kernel methods: kernel reader name and its args
    args = None

    def __init__(self, be):
        self.be = be
        self.bufs = []
        self.resident = 0
        self.challenge_extra = 0
        self.extra = {}  # per-method fields for the record
        self.parts = None  # per-run timing breakdown (dict of lists), if any

    def _buf(self, b):
        self.bufs.append(b)
        return b

    def prepare(self):
        self.be.prepare()

    def answer(self, nonce: int, chains: int, length: int) -> int:
        return self.be.challenge(self.reader, self.args, nonce, chains, length, self.stride)

    def close(self):
        for b in self.bufs:
            b.close()
        self.bufs = []


class Honest(Method):
    name, family, variant = "honest", "honest", "gpu-resident"
    notes = "x in GPU memory; one kernel, one thread per chain, whole chain in registers."

    def __init__(self, be, x, mask_seed=0, mask_rounds=0):
        super().__init__(be)
        self.n = x.size // be.item_bytes
        self.x = self._buf(be.device(x.nbytes))
        be.upload(self.x, x)
        if mask_rounds:
            be.mask_apply(self.x.addr, x.size // 4, mask_seed, mask_rounds)  # holds the masked state
            be.sync()
            self.mask_rounds = mask_rounds
            self.notes = f"masked state (R={mask_rounds}) in GPU memory; same kernel as unmasked honest."
        self.resident = x.nbytes
        self.reader, self.args = "raw", [self.x.addr, self.n]


class ZeroCopy(Method):
    name, family, variant = "offload_zerocopy", "offload", "smart"
    notes = "x in pinned host RAM mapped into the GPU; the honest kernel reads it over PCIe (no CPU round trip)."

    def __init__(self, be, x, stride=1):
        super().__init__(be)
        self.n, self.stride = x.size // be.item_bytes, stride
        self.h = self._buf(be.host(x.nbytes))
        be.upload(self.h, x)
        self.reader, self.args = "raw", [self.h.addr, self.n]


class NaiveOffload(Method):
    name, family, variant = "offload_naive", "offload", "naive"
    notes = "x in host RAM; every step: GPU computes indices, copies them to the CPU, CPU gathers, copies lines back."

    def __init__(self, be, x):
        super().__init__(be)
        self.ib = be.item_bytes
        self.rows = x.reshape(-1, self.ib)
        self.n = self.rows.shape[0]
        self.C = None

    def _scratch(self, C):
        if self.C == C:
            return
        import cupyx

        cp = self.be.cp
        k = self.ib // 8
        self.h, self.idx, self.items = cp.zeros(C, cp.uint64), cp.zeros(C, cp.uint64), cp.zeros(k * C, cp.uint64)
        self.idx_host = cupyx.empty_pinned((C,), np.uint64)
        self.items_host = cupyx.empty_pinned((C, self.ib), np.uint8)
        self.C = C
        self.resident = (16 + self.ib) * C

    def answer(self, nonce, C, L):
        self._scratch(C)
        u = np.uint64
        grid, blk = ((C + 255) // 256,), (256,)
        f = self.be.fn
        f["k_seed_index"](grid, blk, (u(nonce), u(C), u(self.n), u(self.h.data.ptr), u(self.idx.data.ptr)))
        self.idx.get(out=self.idx_host)
        for _ in range(L):
            np.take(self.rows, self.idx_host.view(np.int64), axis=0, out=self.items_host)
            self.items.set(self.items_host.reshape(-1).view(np.uint64))
            f["k_mix_index"](grid, blk, (u(C), u(self.n), u(self.items.data.ptr), u(self.h.data.ptr), u(self.idx.data.ptr)))
            self.idx.get(out=self.idx_host)
        return int(np.bitwise_xor.reduce(self.h.get())) if C else 0


class SwapIn(Method):
    name, family, variant = "offload_swapin", "offload", "bulk"
    notes = ("x in pinned host RAM; on challenge copy all of x to the GPU, then run the honest kernel. "
             "Favourable to the cheater: the destination buffer is preallocated (eviction of secret work not timed).")

    def __init__(self, be, x):
        super().__init__(be)
        self.n, self.nbytes = x.size // be.item_bytes, x.nbytes
        self.h = self._buf(be.host(x.nbytes))
        be.upload(self.h, x)
        self.d = self._buf(be.device(x.nbytes))
        self.challenge_extra = x.nbytes

    def answer(self, nonce, chains, length):
        self.be.cp.cuda.runtime.memcpy(self.d.addr, self.h.addr, self.nbytes, 1)
        return self.be.challenge("raw", [self.d.addr, self.n], nonce, chains, length)


def _upload_comp(m, c: codec.Compressed):
    bufs = [m._buf(m.be.device(a.nbytes)) for a in (c.items, c.cb, c.exc)]
    for b, a in zip(bufs, (c.items, c.cb, c.exc)):
        m.be.upload(b, a)
    return [bufs[0].addr, bufs[1].addr, bufs[2].addr, c.exc_mask, c.block_shift]


class CompPerRead(Method):
    name, family, variant = "compress_perread", "compress", "smart"
    notes = "x compressed in GPU memory (bf16 exponent codec); each read decodes one line on the GPU."

    def __init__(self, be, comp: codec.Compressed, stride=1):
        super().__init__(be)
        self.n, self.stride = comp.n_items, stride
        self.reader, self.args = "comp", [*_upload_comp(self, comp), self.n]
        self.resident = comp.nbytes


class CompCooperative(CompPerRead):
    name, family, variant = "compress_cooperative", "compress", "4-lane-decode"

    def __init__(self, be, comp):
        stride = 1
        if be.kind == "gpu" and be.item_bytes == 64:
            stride = 4
        super().__init__(be, comp, stride=stride)
        self.notes = ("raw state compressed on GPU; four lanes decode separate quarters of each 64-byte line, "
                      "then use the same cooperative hash path as honest. Other backends use scalar decode.")


class CompSplitReader(CompPerRead):
    name, family, variant = "compress_split", "compress", "zero-prefix-wrapper"

    def __init__(self, be, comp):
        super().__init__(be, comp)
        self.reader = "split_comp"
        self.args = [0, *self.args[:-1], 0, self.n]
        self.notes = ("same compressed representation and decoder as compress_perread, through the partial "
                      "reader with an empty raw prefix. Tests whether compiler control flow changes performance.")


class CompBulk(Method):
    name, family, variant = "compress_bulk", "compress", "bulk"
    notes = ("x compressed in GPU memory; on challenge decode all of it on the GPU, then run the honest kernel. "
             "Destination buffer preallocated (favourable to the cheater).")

    def __init__(self, be, comp: codec.Compressed):
        super().__init__(be)
        self.n = comp.n_items
        self.cargs = _upload_comp(self, comp)
        self.d = self._buf(be.device(be.item_bytes * self.n))
        self.resident = comp.nbytes
        self.challenge_extra = be.item_bytes * self.n

    def answer(self, nonce, chains, length):
        self.be.decompress(self.cargs, self.n, self.d.addr)
        return self.be.challenge("raw", [self.d.addr, self.n], nonce, chains, length)


class PartialOffload(Method):
    name, family, variant = "partial_offload", "partial", "offload"

    def __init__(self, be, x, honest_fraction, stride=1):
        super().__init__(be)
        ib = be.item_bytes
        n = x.size // ib
        self.n, self.nd, self.stride, self.honest_fraction = n, int(round(n * honest_fraction)), stride, honest_fraction
        self.d = self._buf(be.device(max(ib * self.nd, 16)))
        self.h = self._buf(be.host(max(ib * (n - self.nd), 16)))
        be.upload(self.d, x[: ib * self.nd])
        be.upload(self.h, x[ib * self.nd :])
        self.resident = ib * self.nd
        self.notes = f"first {honest_fraction:.0%} of lines in GPU memory, rest zero-copy from host RAM"
        self.reader, self.args = "split", [self.d.addr, self.h.addr, self.nd, self.n]


class PartialComp(Method):
    name, family, variant = "partial_compress", "partial", "compress"

    def __init__(self, be, x, honest_fraction, stride=1):
        super().__init__(be)
        ib = be.item_bytes
        n = x.size // ib
        self.n, self.nd, self.stride, self.honest_fraction = n, int(round(n * honest_fraction)), stride, honest_fraction
        self.d = self._buf(be.device(max(ib * self.nd, 16)))
        be.upload(self.d, x[: ib * self.nd])
        tail = codec.encode(x[ib * self.nd :] if self.nd < n else x[:ib], ib)
        self.resident = ib * self.nd + (tail.nbytes if self.nd < n else 0)
        self.notes = f"first {honest_fraction:.0%} of lines raw in GPU memory, rest compressed in GPU memory"
        self.reader, self.args = "split_comp", [self.d.addr, *_upload_comp(self, tail), self.nd, self.n]


class PartialCompOffload(Method):
    """Compress what stays on the GPU, offload only the remainder: frees more than compression alone."""

    name, family, variant = "partial_comp_offload", "partial", "compress+offload"

    def __init__(self, be, x, host_fraction, stride=1):
        super().__init__(be)
        ib = be.item_bytes
        n = x.size // ib
        nd = int(round(n * (1 - host_fraction)))
        self.n, self.nd, self.stride = n, nd, stride
        self.honest_fraction = 0.0
        head = codec.encode(x[: ib * nd] if nd else x[:ib], ib)
        self.h = self._buf(be.host(max(ib * (n - nd), 16)))
        be.upload(self.h, x[ib * nd :])
        self.resident = head.nbytes if nd else 0
        self.extra = dict(host_fraction=host_fraction)
        self.notes = f"first {1 - host_fraction:.0%} of lines compressed in GPU memory, last {host_fraction:.0%} zero-copy from host RAM"
        self.reader, self.args = "comp_host", [*_upload_comp(self, head), self.h.addr, nd, n]


class Hybrid(Method):
    """y is an XOR over independent chains, so a cheater can give a share of the chains to the host CPU
    (which keeps a full copy of x in RAM for free) while the GPU runs a cheating kernel on the rest."""

    family, variant = "hybrid", "gpu+cpu"

    def __init__(self, gpu_method: Method, cpu_be, x_host_buf, cpu_share: float):
        super().__init__(gpu_method.be)
        self.g, self.cpu, self.xh = gpu_method, cpu_be, x_host_buf
        self.name = f"hybrid_{gpu_method.name}"
        self.stride, self.cpu_share = gpu_method.stride, cpu_share
        self.resident, self.challenge_extra = gpu_method.resident, gpu_method.challenge_extra
        self.n = x_host_buf.nbytes // cpu_be.item_bytes
        self.extra = dict(cpu_share=cpu_share, gpu_part=gpu_method.name, cpu_threads=cpu_be.threads)
        self.notes = (f"{1 - cpu_share:.0%} of chains on the GPU ({gpu_method.name}), {cpu_share:.0%} on the host CPU "
                      f"({cpu_be.threads} threads) from a RAM copy, concurrently; XOR of both parts.")

    def answer(self, nonce, C, L):
        cg = C - int(round(C * self.cpu_share))
        if cg:
            self.be.launch(self.g.reader, self.g.args, nonce, cg, L, self.g.stride)  # async
        y_cpu = self.cpu.challenge("raw", [self.xh.addr, self.n], nonce, C, L, first=cg)
        return (self.be.result() if cg else 0) ^ y_cpu


class Recompute(Method):
    name, family, variant = "recompute", "recompute", "full"
    notes = ("KV cache discarded; on challenge re-run the model over the token IDs to rebuild it, then run the honest "
             "kernel. Weights stay resident (they are the prover's legitimate workload).")

    def __init__(self, be, rebuild, n_items):
        super().__init__(be)
        self.rebuild, self.n = rebuild, n_items
        import torch

        if torch.cuda.is_available():  # measure what a rebuild needs on the GPU (KV + activations)
            torch.cuda.synchronize()
            base = torch.cuda.memory_allocated()
            torch.cuda.reset_peak_memory_stats()
            t = rebuild()
            torch.cuda.synchronize()
            self.challenge_extra = int(torch.cuda.max_memory_allocated() - base)
            del t
            torch.cuda.empty_cache()

    def answer(self, nonce, chains, length):
        import torch

        t = self.rebuild()
        if t.is_cuda:
            torch.cuda.synchronize()
        assert t.numel() == self.be.item_bytes * self.n
        y = self.be.challenge("raw", [t.data_ptr(), self.n], nonce, chains, length)
        del t
        return y


class CPUCompute(Method):
    name, family, variant = "cpu_compute", "offload", "host-cpu"

    def __init__(self, cpu_be, x, host_buf=None):
        super().__init__(cpu_be)
        self.n = x.size // cpu_be.item_bytes
        if host_buf is None:
            host_buf = self._buf(cpu_be.device(x.nbytes))
            cpu_be.upload(host_buf, x)
        self.h = host_buf
        self.notes = (f"x in host RAM; the host CPU computes f itself ({cpu_be.threads} threads, 32 chains interleaved "
                      "per thread with prefetch, so many misses are in flight per core).")
        self.extra = dict(cpu_threads=cpu_be.threads)
        self.reader, self.args = "raw", [self.h.addr, self.n]


# ---------------------------------------------------------------- masked state (PRD addendum v2)


class MaskRegenPerRead(Method):
    """Smart mask cheat: raw state compressed in GPU memory + the seed; each read decodes one line and
    regenerates the mask only for the words it touches."""

    name, family, variant = "mask_regen_perread", "mask", "smart"

    def __init__(self, be, comp_raw: codec.Compressed, seed: int, rounds: int, stride=1):
        super().__init__(be)
        self.n, self.stride, self.mask_rounds = comp_raw.n_items, stride, rounds
        self.reader, self.args = "comp_masked", [*_upload_comp(self, comp_raw), seed, rounds, self.n]
        self.resident = comp_raw.nbytes
        self.notes = (f"masked state R={rounds}: GPU holds the RAW state compressed (bf16 codec) + seed; "
                      "each read decodes one line and regenerates its mask words on the fly.")


class MaskRegenCooperative(MaskRegenPerRead):
    name, family, variant = "mask_regen_cooperative", "mask", "4-lane-decode-and-mask"

    def __init__(self, be, comp_raw, seed, rounds):
        super().__init__(be, comp_raw, seed, rounds, stride=4)
        self.notes = (f"masked state R={rounds}: raw compressed state + seed; four lanes each decode "
                      "and mask one quarter-line, sharing the honest cooperative hash path.")


class MaskedCPUCompute(CPUCompute):
    name, family, variant = "mask_cpu_compute", "mask", "pre-masked-host-cpu"

    def __init__(self, cpu_be, masked, rounds):
        super().__init__(cpu_be, masked)
        self.mask_rounds = rounds
        self.notes += " Host RAM holds the already masked bytes; no challenge-time mask regeneration."


class MaskedZeroCopy(ZeroCopy):
    name, family, variant = "mask_offload_zerocopy", "mask", "pre-masked-host"

    def __init__(self, be, masked, rounds):
        super().__init__(be, masked)
        self.mask_rounds = rounds
        self.notes += " Host RAM holds the already masked bytes; no challenge-time mask regeneration."


class MaskRegenGPUBulk(CompBulk):
    name, family, variant = "mask_regen_gpu_bulk", "mask", "gpu-bulk"

    def __init__(self, be, compressed, seed, rounds):
        super().__init__(be, compressed)
        self.seed = seed
        self.mask_rounds = rounds
        if be.kind == "gpu" and be.item_bytes == 64:
            self.stride = 4
        self.notes = ("raw compressed state in GPU memory; each response decodes all bytes into preallocated "
                      "scratch, applies the mask, then challenges the scratch. Requires a full extra state "
                      "buffer while answering; eviction is not timed.")

    def answer(self, nonce, chains, length):
        self.be.decompress(self.cargs, self.n, self.d.addr)
        self.be.mask_apply(self.d.addr, self.n * self.be.item_bytes // 4, self.seed, self.mask_rounds)
        return self.be.challenge("raw", [self.d.addr, self.n], nonce, chains, length, self.stride)


class MaskRegenBulk(Method):
    """PRD addendum C.3: raw state zstd-1 per 4 KB block in CPU RAM + seed. On challenge: decompress all,
    copy to the GPU, regenerate the mask and XOR, run the honest kernel. Four parts timed separately."""

    name, family, variant = "mask_regen_bulk", "mask", "bulk"
    BLOCK = 4096

    def __init__(self, be, x_raw, seed: int, rounds: int, frames=None, workers=1):
        import zstandard

        super().__init__(be)
        self.n, self.nbytes, self.seed, self.mask_rounds = x_raw.size // be.item_bytes, x_raw.nbytes, seed, rounds
        if frames is None:
            frames = compress_4k(x_raw)
        self.frames = frames
        self.workers = max(1, int(workers))
        self.dctx = zstandard.ZstdDecompressor()
        self.stage = self._buf(be.host(x_raw.nbytes))  # pinned staging buffer
        self.d = self._buf(be.device(x_raw.nbytes))  # preallocated (favourable to the cheater)
        self.challenge_extra = x_raw.nbytes
        self.parts = {"decompress_ms": [], "copy_ms": [], "mask_ms": [], "f_ms": []}
        cbytes = sum(len(f) for f in frames)
        self.extra = dict(zstd1_4k_ratio=x_raw.nbytes / cbytes, host_compressed_bytes=cbytes,
                          zstd_decompression_workers=self.workers)
        self.notes = (f"masked state R={rounds}: CPU RAM holds raw state zstd-1 in 4 KB blocks (ratio "
                      f"{x_raw.nbytes / cbytes:.3f}) + seed; decompress, copy, regenerate mask on GPU, then f.")
        try:
            self.dctx.multi_decompress_to_buffer(self.frames[:2], decompressed_sizes=None, threads=1)
            self.multi = True
        except Exception:
            self.multi = False
        self.extra["zstd_multi_buffer"] = self.multi
        self.extra["zstd_decompression_workers"] = self.workers if self.multi else 1
        if not self.multi:
            self.notes += " Multi-buffer API unavailable; serial frame decompression fallback."

    def _decompress(self):
        view = self.stage.view
        if self.multi:
            res = self.dctx.multi_decompress_to_buffer(self.frames, threads=self.workers)
            off = 0
            for i in range(len(res)):
                seg = res[i]
                b = np.frombuffer(seg, np.uint8)
                view[off : off + b.size] = b
                off += b.size
        else:
            off = 0
            for f in self.frames:
                b = np.frombuffer(self.dctx.decompress(f), np.uint8)
                view[off : off + b.size] = b
                off += b.size

    def answer(self, nonce, chains, length):
        be = self.be
        t0 = time.perf_counter_ns()
        self._decompress()
        t1 = time.perf_counter_ns()
        be.cp.cuda.runtime.memcpy(self.d.addr, self.stage.addr, self.nbytes, 1)
        be.sync()
        t2 = time.perf_counter_ns()
        be.mask_apply(self.d.addr, self.nbytes // 4, self.seed, self.mask_rounds)
        be.sync()
        t3 = time.perf_counter_ns()
        y = be.challenge("raw", [self.d.addr, self.n], nonce, chains, length)
        t4 = time.perf_counter_ns()
        for k, a, b in (("decompress_ms", t0, t1), ("copy_ms", t1, t2), ("mask_ms", t2, t3), ("f_ms", t3, t4)):
            self.parts[k].append((b - a) / 1e6)
        return y


def compress_4k(x: np.ndarray, level: int = 1) -> list[bytes]:
    import zstandard

    z = zstandard.ZstdCompressor(level=level)
    mv = memoryview(x)
    return [z.compress(mv[o : o + MaskRegenBulk.BLOCK]) for o in range(0, x.size, MaskRegenBulk.BLOCK)]


# === masked-partial ===
class MaskedPartialOffload(PartialOffload):
    """Keep already-masked bytes on both sides; no response-time regeneration."""

    def __init__(self, be, masked, host_fraction, rounds, stride=1):
        super().__init__(be, masked, 1 - host_fraction, stride)
        self.mask_rounds = rounds
        self.extra = dict(host_fraction=host_fraction, pre_masked_host=bool(rounds))
        self.notes = (f"last {host_fraction:.4%} of lines in mapped pinned host RAM; "
                      f"both portions already masked (R={rounds}); no mask regeneration timed")


# === redteam ===
# Registration is additive: normal benchmark methods and their timing are unchanged.
from . import backend as _redteam_backend

_redteam_backend.READERS["redteam_split"] = "qqqqqiqiiq"
_redteam_backend.READERS["redteam_split8"] = "qqqqqiqiiq"
_redteam_backend.READERS["redteam_raw8"] = "qq"
_redteam_backend.READERS["redteam_split16"] = "qqqqqiqiiq"
_redteam_backend.READERS["redteam_split32"] = "qqqqqiqiiq"
_redteam_backend.READERS["redteam_raw16"] = "qq"
_redteam_backend.READERS["redteam_raw32"] = "qq"


class RedteamPartialCompression(Method):
    name, family, variant = "redteam_partial_compress", "redteam", "masked-prefix-compressed-suffix"

    def __init__(self, be, raw, seed, rounds, honest_fraction, stride=4, cold=False, compressed=None):
        super().__init__(be)
        self.n = raw.size // be.item_bytes
        self.nd = int(round(self.n * honest_fraction))
        self.mask_rounds = rounds
        self.honest_fraction = honest_fraction
        self.stride = stride
        prefix_bytes = self.nd * be.item_bytes
        self.d = self._buf(be.device(max(prefix_bytes, 16)))
        be.upload(self.d, raw[:prefix_bytes])
        if rounds and prefix_bytes:
            be.mask_apply(self.d.addr, prefix_bytes // 4, seed, rounds)
            be.sync()
        tail = raw[prefix_bytes:]
        if not tail.size:
            tail = raw[:be.item_bytes]
        if compressed is None:
            compressed = codec.encode(tail, be.item_bytes)
        if compressed.n_items != tail.size // be.item_bytes:
            raise ValueError("compressed suffix has the wrong number of lines")
        self.resident = max(prefix_bytes, 16) + compressed.nbytes
        self.reader = "redteam_split8" if stride == 8 else "redteam_split"
        if stride in (16, 32):
            self.reader = f"redteam_split{stride}"
        self.args = [self.d.addr, *_upload_comp(self, compressed), self.nd, seed, rounds, self.n]
        if be.kind == "gpu" and be.item_bytes == 64:
            name = "k_redteam_split_q4"
            be.fn[name] = be.mod.get_function(name)
            if cold:
                if stride != 4:
                    raise ValueError("cold decoder requires stride 4")
                name = "k_redteam_cold_q4"
                be.fn[name] = be.mod.get_function(name)
                self.variant += "-cold"
                self.extra["cold_decoder"] = True
        self.notes = (
            "Pre-masked raw prefix in HBM; raw bf16-compressed suffix in HBM. "
            "Only suffix reads decode and regenerate the mask, using global word indices. "
            "No answer reuse, host reads, or challenge-time scratch state."
        )
        self.extra.update(compressed_suffix_bytes=compressed.nbytes, raw_prefix_bytes=prefix_bytes)
        self.cold = cold

    def answer(self, nonce, chains, length):
        if not self.cold or self.be.kind != "gpu":
            return super().answer(nonce, chains, length)
        backend = self.be
        block = backend.block_for(chains * 4)
        backend.last_block = block
        grid = max(1, (chains * 4 + block - 1) // block)
        tail = [
            np.uint64(nonce), np.uint64(chains), np.uint32(length), np.uint32(4),
            np.uint64(0), np.uint64(backend.y.data.ptr),
        ]
        arguments = _redteam_backend._cast("qqqqqiqiiq", self.args) + tail
        backend.fn["k_redteam_cold_q4"]((grid,), (block,), tuple(arguments))
        return backend.result()


def redteam_honest_lanes(honest, stride):
    method = Method(honest.be)
    method.name, method.family, method.variant = "honest", "honest", f"redteam-{stride}-lane-fetch"
    method.reader = f"redteam_raw{stride}"
    method.args = honest.args
    method.stride = stride
    method.resident = honest.resident
    method.mask_rounds = honest.mask_rounds
    method.notes = f"Matched {stride}-lane honest layout; coalesced line fetch, same hash and reduction."
    return method


def redteam_honest8(honest):
    return redteam_honest_lanes(honest, 8)
