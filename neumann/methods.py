"""The honest prover and every cheater. Each holds the state its own way and answers a nonce with y.

`resident` is the GPU memory that holds the state between challenges (what a cheater cannot use for secret
work). `challenge_extra` is GPU memory a method additionally needs while answering (bulk methods).
Memory freed = state bytes - resident.
"""

import numpy as np

from . import codec


class Method:
    name = family = variant = ""
    notes = ""
    stride = 1
    honest_fraction = None

    def __init__(self, be):
        self.be = be
        self.bufs = []
        self.resident = 0
        self.challenge_extra = 0

    def _buf(self, b):
        self.bufs.append(b)
        return b

    def prepare(self):
        self.be.prepare()

    def answer(self, nonce: int, chains: int, length: int) -> int:
        raise NotImplementedError

    def close(self):
        for b in self.bufs:
            b.close()
        self.bufs = []


class Honest(Method):
    name, family, variant = "honest", "honest", "gpu-resident"
    notes = "x in GPU memory; one kernel, one thread per chain, whole chain in registers."

    def __init__(self, be, x):
        super().__init__(be)
        self.n = x.size // 16
        self.x = self._buf(be.device(x.nbytes))
        be.upload(self.x, x)
        self.resident = x.nbytes

    def answer(self, nonce, chains, length):
        return self.be.challenge("raw", [self.x.addr, self.n], nonce, chains, length)


class ZeroCopy(Method):
    name, family, variant = "offload_zerocopy", "offload", "smart"
    notes = "x in pinned host RAM mapped into the GPU; the honest kernel reads it over PCIe (no CPU round trip)."

    def __init__(self, be, x, stride=1):
        super().__init__(be)
        self.n, self.stride = x.size // 16, stride
        self.h = self._buf(be.host(x.nbytes))
        be.upload(self.h, x)

    def answer(self, nonce, chains, length):
        return self.be.challenge("raw", [self.h.addr, self.n], nonce, chains, length, self.stride)


class NaiveOffload(Method):
    name, family, variant = "offload_naive", "offload", "naive"
    notes = "x in host RAM; every step: GPU computes indices, copies them to the CPU, CPU gathers, copies items back."

    def __init__(self, be, x):
        super().__init__(be)
        self.rows = x.reshape(-1, 16)
        self.n = self.rows.shape[0]
        self.C = None

    def _scratch(self, C):
        if self.C == C:
            return
        import cupyx

        cp = self.be.cp
        self.h, self.idx, self.items = cp.zeros(C, cp.uint64), cp.zeros(C, cp.uint64), cp.zeros(2 * C, cp.uint64)
        self.idx_host = cupyx.empty_pinned((C,), np.uint64)
        self.items_host = cupyx.empty_pinned((C, 16), np.uint8)
        self.C = C
        self.resident = 32 * C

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
        self.n, self.nbytes = x.size // 16, x.nbytes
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
    notes = "x compressed in GPU memory (bf16 exponent codec); each read decodes one item on the GPU."

    def __init__(self, be, comp: codec.Compressed, stride=1):
        super().__init__(be)
        self.n, self.stride = comp.n_items, stride
        self.args = _upload_comp(self, comp)
        self.resident = comp.nbytes

    def answer(self, nonce, chains, length):
        return self.be.challenge("comp", [*self.args, self.n], nonce, chains, length, self.stride)


class CompBulk(Method):
    name, family, variant = "compress_bulk", "compress", "bulk"
    notes = ("x compressed in GPU memory; on challenge decode all of it on the GPU, then run the honest kernel. "
             "Destination buffer preallocated (favourable to the cheater).")

    def __init__(self, be, comp: codec.Compressed):
        super().__init__(be)
        self.n = comp.n_items
        self.args = _upload_comp(self, comp)
        self.d = self._buf(be.device(16 * self.n))
        self.resident = comp.nbytes
        self.challenge_extra = 16 * self.n

    def answer(self, nonce, chains, length):
        self.be.decompress(self.args, self.n, self.d.addr)
        return self.be.challenge("raw", [self.d.addr, self.n], nonce, chains, length)


class PartialOffload(Method):
    name, family, variant = "partial_offload", "partial", "offload"

    def __init__(self, be, x, honest_fraction, stride=1):
        super().__init__(be)
        n = x.size // 16
        self.n, self.nd, self.stride, self.honest_fraction = n, int(round(n * honest_fraction)), stride, honest_fraction
        self.d = self._buf(be.device(max(16 * self.nd, 16)))
        self.h = self._buf(be.host(max(16 * (n - self.nd), 16)))
        be.upload(self.d, x[: 16 * self.nd])
        be.upload(self.h, x[16 * self.nd :])
        self.resident = 16 * self.nd
        self.notes = f"first {honest_fraction:.0%} of items in GPU memory, rest zero-copy from host RAM"

    def answer(self, nonce, chains, length):
        return self.be.challenge("split", [self.d.addr, self.h.addr, self.nd, self.n], nonce, chains, length, self.stride)


class PartialComp(Method):
    name, family, variant = "partial_compress", "partial", "compress"

    def __init__(self, be, x, honest_fraction, stride=1, block_shift=codec.BLOCK_SHIFT):
        super().__init__(be)
        n = x.size // 16
        self.n, self.nd, self.stride, self.honest_fraction = n, int(round(n * honest_fraction)), stride, honest_fraction
        self.d = self._buf(be.device(max(16 * self.nd, 16)))
        be.upload(self.d, x[: 16 * self.nd])
        tail = codec.encode(x[16 * self.nd :] if self.nd < n else x[:16], block_shift)
        self.args = _upload_comp(self, tail)
        self.resident = 16 * self.nd + (tail.nbytes if self.nd < n else 0)
        self.notes = f"first {honest_fraction:.0%} of items raw in GPU memory, rest compressed in GPU memory"

    def answer(self, nonce, chains, length):
        return self.be.challenge("split_comp", [self.d.addr, *self.args, self.nd, self.n], nonce, chains, length,
                                 self.stride)


class Recompute(Method):
    name, family, variant = "recompute", "recompute", "full"
    notes = ("KV cache discarded; on challenge re-run the model over the token IDs to rebuild it, then run the honest "
             "kernel. Weights stay resident (they are the prover's legitimate workload).")

    def __init__(self, be, rebuild, n_items):
        super().__init__(be)
        self.rebuild, self.n = rebuild, n_items

    def answer(self, nonce, chains, length):
        import torch

        t = self.rebuild()
        if t.is_cuda:
            torch.cuda.synchronize()
        assert t.numel() == 16 * self.n
        y = self.be.challenge("raw", [t.data_ptr(), self.n], nonce, chains, length)
        del t
        return y


class CPUCompute(Method):
    name, family, variant = "cpu_compute", "offload", "host-cpu"
    notes = "x in host RAM; the host CPU computes f itself (kernels.cu compiled for the CPU, OpenMP over chains)."

    def __init__(self, cpu_be, x):
        super().__init__(cpu_be)
        self.n = x.size // 16
        self.h = self._buf(cpu_be.device(x.nbytes))
        cpu_be.upload(self.h, x)
        if not cpu_be.openmp:
            self.notes += " Built without OpenMP (single thread)."

    def answer(self, nonce, chains, length):
        return self.be.challenge("raw", [self.h.addr, self.n], nonce, chains, length)
