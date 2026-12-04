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
    "comp": "qqqqiq",  # items, cb, exc, exc_mask, block_shift, n_items
    "split_comp": "qqqqqiqq",  # dev, items, cb, exc, exc_mask, block_shift, n_dev, n_items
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

    def __init__(self, block: int = 256):
        import cupy as cp
        import cupyx

        self.cp = cp
        self.block = block
        self.mod = cp.RawModule(code=SRC, options=("--std=c++17",))
        names = ["k_" + r for r in READERS] + ["k_decompress", "k_seed_index", "k_mix_index"]
        self.fn = {n: self.mod.get_function(n) for n in names}
        self.y = cp.zeros(1, dtype=cp.uint64)
        self.y_host = cupyx.empty_pinned((1,), dtype=np.uint64)
        props = cp.cuda.runtime.getDeviceProperties(0)
        self.props = props
        self.sm_count = props["multiProcessorCount"]
        self.max_threads_per_sm = props["maxThreadsPerMultiProcessor"]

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

    def launch(self, reader: str, args, nonce: int, chains: int, length: int, stride: int = 1, out: int = 0):
        grid = (chains * stride + self.block - 1) // self.block
        tail = [np.uint64(nonce), np.uint64(chains), np.uint32(length), np.uint32(stride), np.uint64(out),
                np.uint64(self.y.data.ptr)]
        self.fn["k_" + reader]((max(grid, 1),), (self.block,), tuple(_cast(READERS[reader], args) + tail))

    def result(self) -> int:
        self.y.get(out=self.y_host)  # waits for the kernel, copies 8 bytes
        return int(self.y_host[0])

    def challenge(self, reader: str, args, nonce: int, chains: int, length: int, stride: int = 1, out: int = 0) -> int:
        self.launch(reader, args, nonce, chains, length, stride, out)
        return self.result()

    def decompress(self, comp_args, n_items: int, dst: int):
        grid = min((n_items + self.block - 1) // self.block, self.sm_count * 16)
        self.fn["k_decompress"]((max(grid, 1),), (self.block,), tuple(_cast("qqqqiqq", [*comp_args, n_items, dst])))


class CPUBackend:
    kind = "cpu"

    def __init__(self):
        self.lib, self.openmp = _build_cpu_lib()
        u64, u32 = ctypes.c_uint64, ctypes.c_uint32
        for r, sig in READERS.items():
            f = getattr(self.lib, "c_" + r)
            f.restype = u64
            f.argtypes = [u64 if t == "q" else u32 for t in sig] + [u64, u64, u32, u64]
        self.lib.c_decompress.restype = None
        self.lib.c_decompress.argtypes = [u64, u64, u64, u64, u32, u64, u64]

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

    def challenge(self, reader: str, args, nonce: int, chains: int, length: int, stride: int = 1, out: int = 0) -> int:
        return int(getattr(self.lib, "c_" + reader)(*args, nonce, chains, length, out))

    def decompress(self, comp_args, n_items: int, dst: int):
        self.lib.c_decompress(*comp_args, n_items, dst)


def _build_cpu_lib():
    cxx = os.environ.get("CXX") or shutil.which("c++") or shutil.which("g++") or shutil.which("clang++")
    if not cxx:
        raise RuntimeError("CPU backend needs a C++ compiler (c++, g++ or clang++)")
    tag = hashlib.sha256(SRC.encode()).hexdigest()[:12]
    CACHE.mkdir(parents=True, exist_ok=True)
    base = ["-O3", "-std=c++17", "-shared", "-fPIC", "-x", "c++", str(SRC_PATH)]
    for omp, flags in ((True, ["-fopenmp"]), (False, ["-Wno-unknown-pragmas"])):
        so = CACHE / f"kernels_{tag}_{'omp' if omp else 'serial'}.so"
        if not so.exists():
            r = subprocess.run([cxx, *base, *flags, "-o", str(so)], capture_output=True, text=True)
            if r.returncode != 0:
                if omp:
                    continue
                raise RuntimeError(f"CPU kernel build failed:\n{r.stderr}")
        return ctypes.CDLL(str(so)), omp
    raise RuntimeError("unreachable")
