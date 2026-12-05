"""Standalone mask_throughput comparison. Run with python -m experiments.crypto_mask <MiB>."""

import json
import statistics
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from neumann.backend import GPUBackend


# draft-strombergson-chacha-test-vectors-01, TC1 (256-bit key, counters 0 and 1).
CHACHA8 = bytes.fromhex(
    "3e00ef2f895f40d67f5bb8e81f09a5a12c840ec3ce9a7f3b181be188ef711a1e"
    "984ce172b9216f419f445367456d5619314a42a3da86b001387bfdb80e0cfe42"
    "d2aefa0deaa5c151bf0adb6c01f2a5adc0fd581259f9a2aadcf20f8fd566a26b"
    "5032ec38bbc5da98ee0c6f568b872a65a08abf251deb21bb4b56e5d8821e68aa"
)
# RFC 8439 section 2.3.2, serialized in little-endian order.
CHACHA20 = bytes.fromhex(
    "10f1e7e4d13b5915500fdd1fa32071c4c7d1f4c733c068030422aa9ac3d46c4e"
    "d2826446079faa0914c2d705d98b02a2b5129cd1de164eb9cbd083e8a2503c4e"
)
RFC_KEY_NONCE = bytes(range(32)) + bytes.fromhex("000000090000004a00000000")


def launch(backend, kernel, args, blocks):
    backend.scratch32.fill(0)
    kernel(backend._grid(blocks), (backend.block,), (*args, backend.scratch32))
    return int(backend.scratch32.get()[0])


def checked_kernels(backend, rounds):
    cp = backend.cp
    source = Path(__file__).with_suffix(".cu").read_text()
    module = cp.RawModule(code=source, options=("--std=c++17", f"-DCHACHA_ROUNDS={rounds}"))
    if rounds == 8:
        key_nonce, first, expected = bytes(44), 0, CHACHA8
    else:
        key_nonce, first, expected = RFC_KEY_NONCE, 1, CHACHA20
    key = cp.asarray(np.frombuffer(key_nonce, dtype="<u4"))
    blocks = len(expected) // 64
    words = cp.empty(blocks * 16, dtype=cp.uint32)
    module.get_function("block_vector")((1,), (blocks,), (key, np.uint32(first), words))
    if words.get().tobytes() != expected:
        raise ValueError(f"ChaCha{rounds} block output differs from published vector")

    # Check the actual timed entry points too, with nonuniform stream input.
    mask = np.frombuffer(expected, dtype="<u4")
    data = np.arange(mask.size, dtype=np.uint32)
    unmasked = (data ^ mask).reshape(-1, 4).sum(axis=1, dtype=np.uint32)
    generate = module.get_function("generate")
    stream = module.get_function("stream")
    args = (key, np.uint32(first), np.uint32(blocks))
    if launch(backend, generate, args, blocks) != np.bitwise_xor.reduce(mask):
        raise ValueError(f"ChaCha{rounds} generation checksum mismatch")
    if launch(backend, stream, (*args, cp.asarray(data)), blocks) != np.bitwise_xor.reduce(unmasked):
        raise ValueError(f"ChaCha{rounds} stream checksum mismatch")
    return generate, stream


def measure(backend, generate, stream, size_bytes):
    # Warm up clocks and exclude JIT. As in bench.py, the timed interval
    # includes scratch reset, kernel launch, reduction and checksum readback.
    until = time.monotonic() + 0.3
    while time.monotonic() < until:
        generate()
        stream()
    samples = {"generate": [], "stream": []}
    checksums = {}
    for _ in range(5):
        for name, operation in (("generate", generate), ("stream", stream)):
            backend.sync()
            start = time.perf_counter_ns()
            checksum = operation()
            samples[name].append((time.perf_counter_ns() - start) / 1e6)
            if checksums.setdefault(name, checksum) != checksum:
                raise ValueError(f"{name} checksum changed across repetitions")
    gbps = size_bytes / statistics.median(samples["generate"]) / 1e6
    return dict(timing_ms=samples, checksums=checksums, mask_throughput_GBps=gbps,
                mask_vs_hbm=gbps / backend.theoretical_bw_GBps(),
                stream_unmask_GBps=size_bytes / statistics.median(samples["stream"]) / 1e6)


def run(size_mib):
    if not 1 <= size_mib <= 4096:
        raise ValueError("expected 1–4096 MiB")
    backend = GPUBackend(64)
    cp = backend.cp
    kernels = {rounds: checked_kernels(backend, rounds) for rounds in (8, 20)}
    key = cp.asarray(np.frombuffer(RFC_KEY_NONCE, dtype="<u4"))
    size_bytes = size_mib << 20
    blocks = size_bytes // 64
    words = size_bytes // 4
    data = cp.random.RandomState(7).randint(0, 2**32, size=words, dtype=cp.uint32)
    props = backend.props
    results = dict(created_utc=datetime.now(timezone.utc).isoformat(), gpu=props["name"].decode(),
                   gpu_uuid=subprocess.check_output(["nvidia-smi", "--query-gpu=uuid", "--format=csv,noheader"],
                                                    text=True).strip(),
                   memory_clock_khz=props["memoryClockRate"], memory_bus_bits=props["memoryBusWidth"],
                   theoretical_mem_bw_GBps=backend.theoretical_bw_GBps(), size_bytes=size_bytes,
                   l2_bytes=props["l2CacheSize"], cupy=cp.__version__,
                   cuda_driver=cp.cuda.runtime.driverGetVersion(), block_threads=backend.block,
                   grid_blocks=backend._grid(blocks)[0], vector_and_checksum_checks_passed=[8, 20], records={})
    seed = 0x5EED1234
    results["records"]["mask_word R=1"] = measure(
        backend, lambda: backend.mask_gen(words, seed, 1),
        lambda: backend.mask_stream(data.data.ptr, words, seed, 1), size_bytes)
    args = (key, np.uint32(1), np.uint32(blocks))
    for rounds, (generate, stream) in kernels.items():
        record = measure(backend, lambda: launch(backend, generate, args, blocks),
                         lambda: launch(backend, stream, (*args, data), blocks), size_bytes)
        record["generate_registers_per_thread"] = generate.num_regs
        record["generate_local_bytes_per_thread"] = generate.local_size_bytes
        results["records"][f"ChaCha{rounds}"] = record
    return results


if __name__ == "__main__":
    print(json.dumps(run(int(sys.argv[1])), indent=2))
