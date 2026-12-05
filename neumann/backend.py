"""Execution backends. Both run neumann/kernels.cu.

GPU: CuPy compiles kernels.cu with NVRTC; kernels get raw u64 addresses, so device memory and mapped
     pinned host memory (zero-copy) go through the same code path.
CPU: the host C++ compiler builds kernels.cu into a shared library (OpenMP if available), called via ctypes.
     Used for laptop development (CPU mode) and for the "host CPU computes f" cheat.
"""

import ctypes
import hashlib
import os
import shutil
import subprocess
from pathlib import Path

import numpy as np

SRC_PATH = Path(__file__).parent / "kernels.cu"
SRC = SRC_PATH.read_text()
CACHE = Path(os.environ.get("NEUMANN_CACHE", Path.home() / ".cache" / "neumann"))

# Reader-specific kernel arguments, before the shared tail. q = u64, i = u32.
READERS = {
    "raw": "qq",  # x, n_items
    "split": "qqqq",  # dev, host, n_dev, n_items
    "split_remask": "qqqqiiii",  # dev, peer_tail, n_dev, n_items, source_seed, source_rounds, target_seed, target_rounds
    "comp": "qqqqiq",  # items, cb, exc, exc_mask, block_shift, n_items
    "split_comp": "qqqqqiqq",  # dev, items, cb, exc, exc_mask, block_shift, n_dev, n_items
    "comp_masked": "qqqqiiiq",  # items, cb, exc, exc_mask, block_shift, seed, rounds, n_items
    "comp_host": "qqqqiqqq",  # items, cb, exc, exc_mask, block_shift, host, n_dev, n_items
}


def aligned_empty(nbytes: int, align: int = 256) -> np.ndarray:
    raw = np.empty(nbytes + align, np.uint8)
    off = (-raw.ctypes.data) % align
    return raw[off : off + nbytes]


class Buf:
    """Byte buffer with an address kernels can dereference. kind: device | host (mapped pinned) | cpu."""

    def __init__(self, addr: int, nbytes: int, kind: str, view=None, keep=None, free=None):
        self.addr, self.nbytes, self.kind, self.view, self._keep, self._free = addr, nbytes, kind, view, keep, free

    def close(self):
        if self._free:
            self._free()
            self._free = None
        self._keep = self.view = None


def _cast(sig: str, args) -> list:
    return [np.uint64(a) if t == "q" else np.uint32(a) for t, a in zip(sig, args, strict=True)]


class GPUBackend:
    kind = "gpu"

    def __init__(self, item_bytes: int, block: int = 256):
        import cupy as cp
        import cupyx

        self.cp = cp
        self.block = block
        self.item_bytes = item_bytes
        self.mod = cp.RawModule(code=SRC, options=("--std=c++17", f"-DITEM_U64={item_bytes // 8}"))
        names = ["k_" + r for r in READERS] + ["k_decompress", "k_seed_index", "k_mix_index", "k_mask_apply",
                                               "k_mask_gen", "k_mask_stream", "k_gather"]
        if item_bytes == 64:
            names += ["k_raw_q4", "k_split_q4", "k_split_remask_q4", "k_comp_q4", "k_comp_masked_q4"]
        self.fn = {n: self.mod.get_function(n) for n in names}
        self.y = cp.zeros(1, dtype=cp.uint64)
        self.y_host = cupyx.empty_pinned((1,), dtype=np.uint64)
        props = cp.cuda.runtime.getDeviceProperties(0)
        self.props = props
        self.sm_count = props["multiProcessorCount"]
        self.max_threads_per_sm = props["maxThreadsPerMultiProcessor"]
        self.scratch32 = cp.zeros(1, dtype=cp.uint32)
        self.last_block = block

    def theoretical_bw_GBps(self) -> float | None:
        """2 transfers/clock x memory clock x bus width (from the device properties)."""
        clk, bus = self.props.get("memoryClockRate"), self.props.get("memoryBusWidth")
        return 2 * clk * 1e3 * bus / 8 / 1e9 if clk and bus else None

    def _grid(self, n):
        return (max(1, min((n + self.block - 1) // self.block, self.sm_count * 32)),)

    def mask_apply(self, addr: int, n_words: int, seed: int, rounds: int):
        self.fn["k_mask_apply"](self._grid(n_words), (self.block,),
                                (np.uint64(addr), np.uint64(n_words), np.uint32(seed), np.uint32(rounds)))

    def mask_gen(self, n_words: int, seed: int, rounds: int) -> int:
        self.scratch32.fill(0)
        self.fn["k_mask_gen"](self._grid(n_words), (self.block,), (np.uint64(n_words), np.uint32(seed),
                              np.uint32(rounds), np.uint64(self.scratch32.data.ptr)))
        return int(self.scratch32.get()[0])

    def mask_stream(self, addr: int, n_words: int, seed: int, rounds: int) -> int:
        self.scratch32.fill(0)
        self.fn["k_mask_stream"](self._grid(n_words // 4), (self.block,), (np.uint64(addr), np.uint64(n_words),
                                 np.uint32(seed), np.uint32(rounds), np.uint64(self.scratch32.data.ptr)))
        return int(self.scratch32.get()[0])

    # -- memory
    def device(self, nbytes: int) -> Buf:
        arr = self.cp.empty(max(nbytes, 16), dtype=self.cp.uint8)
        return Buf(arr.data.ptr, nbytes, "device", keep=arr)

    def host(self, nbytes: int) -> Buf:
        """Pinned host memory mapped into the GPU address space (zero-copy)."""
        rt = self.cp.cuda.runtime
        ptr = rt.hostAlloc(max(nbytes, 16), getattr(rt, "hostAllocMapped", 2))
        dptr = rt.pointerGetAttributes(ptr).devicePointer  # == ptr under unified virtual addressing
        view = np.frombuffer((ctypes.c_uint8 * max(nbytes, 16)).from_address(ptr), np.uint8)[:nbytes]
        return Buf(dptr, nbytes, "host", view=view, free=lambda: rt.freeHost(ptr))

    def upload(self, buf: Buf, arr: np.ndarray, offset: int = 0):
        arr = np.ascontiguousarray(arr).view(np.uint8).reshape(-1)
        if buf.kind == "device":
            self.cp.cuda.runtime.memcpy(buf.addr + offset, arr.ctypes.data, arr.nbytes, 1)  # H2D
        else:
            buf.view[offset : offset + arr.nbytes] = arr

    def download(self, buf: Buf, nbytes: int | None = None) -> np.ndarray:
        n = buf.nbytes if nbytes is None else nbytes
        out = np.empty(n, np.uint8)
        self.cp.cuda.runtime.memcpy(out.ctypes.data, buf.addr, n, 2)  # D2H
        return out

    def device_used(self) -> int:
        return self.cp.get_default_memory_pool().used_bytes()

    def sync(self):
        self.cp.cuda.Device().synchronize()

    # -- challenge
    def prepare(self):
        """Nonce-independent prep, done before the clock starts (same for every method)."""
        self.y.fill(0)
        self.sync()

    def block_for(self, threads: int) -> int:
        """Largest block (<= self.block, multiple of 32) that still puts work on every SM. Same rule for all methods."""
        b = self.block
        while b > 32 and (threads + b - 1) // b < self.sm_count:
            b //= 2
        return b

    def kernel_info(self) -> dict:
        out = {}
        for n, f in self.fn.items():
            try:
                a = f.attributes
                out[n] = dict(num_regs=a.get("num_regs"), local_size_bytes=a.get("local_size_bytes"))
            except Exception as e:  # attribute query is best effort
                out[n] = dict(error=repr(e))
        return out

    def gather(self, addr: int, n_items: int, nonce: int, chains: int, length: int) -> int:
        b = self.block_for(chains)
        self.fn["k_gather"](((chains + b - 1) // b,), (b,), (np.uint64(addr), np.uint64(n_items), np.uint64(nonce),
                            np.uint64(chains), np.uint32(length), np.uint64(self.y.data.ptr)))
        return self.result()

    def launch(self, reader: str, args, nonce: int, chains: int, length: int, stride: int = 1, out: int = 0):
        """stride 1: one chain per thread. stride 32: one chain per warp (31 lanes idle). stride 4: four lanes
        cooperate on each chain's 64-byte line fetch (raw and split readers, 64-byte lines only)."""
        name = "k_" + reader + ("_q4" if stride == 4 else "")
        block = self.block_for(chains * stride)
        self.last_block = block
        grid = (chains * stride + block - 1) // block
        tail = [np.uint64(nonce), np.uint64(chains), np.uint32(length), np.uint32(stride), np.uint64(out),
                np.uint64(self.y.data.ptr)]
        self.fn[name]((max(grid, 1),), (block,), tuple(_cast(READERS[reader], args) + tail))

    def result(self) -> int:
        self.y.get(out=self.y_host)  # waits for the kernel, copies 8 bytes
        return int(self.y_host[0])

    def challenge(self, reader: str, args, nonce: int, chains: int, length: int, stride: int = 1, out: int = 0) -> int:
        self.launch(reader, args, nonce, chains, length, stride, out)
        return self.result()

    def decompress(self, comp_args, n_items: int, dst: int):
        self.fn["k_decompress"](self._grid(n_items), (self.block,), tuple(_cast("qqqqiqq", [*comp_args, n_items, dst])))


class CPUBackend:
    kind = "cpu"

    def __init__(self, item_bytes: int):
        self.item_bytes = item_bytes
        self.lib, self.openmp = _build_cpu_lib(item_bytes)
        assert self.lib.c_item_u64() == item_bytes // 8
        u64, u32 = ctypes.c_uint64, ctypes.c_uint32
        for r, sig in READERS.items():
            f = getattr(self.lib, "c_" + r)
            f.restype = u64
            f.argtypes = [u64 if t == "q" else u32 for t in sig] + [u64, u64, u64, u32, u64]
        self.lib.c_decompress.restype = None
        self.lib.c_decompress.argtypes = [u64, u64, u64, u64, u32, u64, u64]
        self.threads = self.lib.c_threads()
        self.last_block = None
        self.lib.c_mask_apply.restype = None
        self.lib.c_mask_apply.argtypes = [u64, u64, u32, u32]

    def mask_apply(self, addr: int, n_words: int, seed: int, rounds: int):
        self.lib.c_mask_apply(addr, n_words, seed, rounds)

    def device(self, nbytes: int) -> Buf:
        a = aligned_empty(nbytes)
        return Buf(a.ctypes.data, nbytes, "cpu", view=a, keep=a)

    host = device

    def upload(self, buf: Buf, arr: np.ndarray, offset: int = 0):
        arr = np.ascontiguousarray(arr).view(np.uint8).reshape(-1)
        buf.view[offset : offset + arr.nbytes] = arr

    def download(self, buf: Buf, nbytes: int | None = None) -> np.ndarray:
        return buf.view[: buf.nbytes if nbytes is None else nbytes].copy()

    def device_used(self) -> int:
        return 0

    def sync(self):
        pass

    def prepare(self):
        pass

    def challenge(self, reader: str, args, nonce: int, chains: int, length: int, stride: int = 1, out: int = 0,
                  first: int = 0) -> int:
        """Chains [first, chains). stride is a GPU concept and is ignored here."""
        return int(getattr(self.lib, "c_" + reader)(*args, nonce, first, chains, length, out))

    def decompress(self, comp_args, n_items: int, dst: int):
        self.lib.c_decompress(*comp_args, n_items, dst)


def _build_cpu_lib(item_bytes: int):
    cxx = os.environ.get("CXX") or shutil.which("c++") or shutil.which("g++") or shutil.which("clang++")
    if not cxx:
        raise RuntimeError("CPU backend needs a C++ compiler (c++, g++ or clang++)")
    tag = hashlib.sha256(SRC.encode()).hexdigest()[:12]
    CACHE.mkdir(parents=True, exist_ok=True)
    base = ["-O3", "-std=c++17", "-shared", "-fPIC", f"-DITEM_U64={item_bytes // 8}", "-x", "c++", str(SRC_PATH)]
    for omp, flags in ((True, ["-fopenmp"]), (False, ["-Wno-unknown-pragmas"])):
        so = CACHE / f"kernels_{tag}_i{item_bytes}_{'omp' if omp else 'serial'}.so"
        if not so.exists():
            r = subprocess.run([cxx, *base, *flags, "-o", str(so)], capture_output=True, text=True)
            if r.returncode != 0:
                if omp:
                    continue
                raise RuntimeError(f"CPU kernel build failed:\n{r.stderr}")
        return ctypes.CDLL(str(so)), omp
    raise RuntimeError("unreachable")
