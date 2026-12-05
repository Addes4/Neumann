"""Isolated reader tests; GPU compilation failures are never converted to skips."""

import os
import hashlib
import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from neumann import backend, codec_lines, ref
from neumann.codec_lines_gpu import CUDA, CompLines, LinesModule, source_sha256


def synthetic_state(item_bytes, mode):
    values_per_line = item_bytes // 2
    exponents = np.resize(np.arange(15, dtype=np.uint16), (601, values_per_line))
    if mode == "mixed":
        exponents[::2, -1] = 15 + np.arange(301, dtype=np.uint16) % 241
    elif mode == "all_fallback":
        exponents[:, 0] = 15 + np.arange(601, dtype=np.uint16) % 241
    packed = np.arange(exponents.size, dtype=np.uint16).reshape(exponents.shape) & 255
    values = (exponents << 7) | ((packed & 128) << 8) | (packed & 127)
    return values.astype("<u2").view(np.uint8).reshape(-1)


@pytest.mark.parametrize("item_bytes", [16, 64])
@pytest.mark.parametrize("mode", ["ordinary", "mixed", "all_fallback"])
def test_synthetic_inputs_hit_intended_paths(item_bytes, mode):
    state = synthetic_state(item_bytes, mode)
    compressed = codec_lines.encode(state, item_bytes, block_shift=10)
    if mode == "ordinary":
        assert compressed.n_fallback == 0
    elif mode == "mixed":
        assert compressed.n_fallback == 301
    else:
        assert compressed.n_fallback == compressed.n_items
    assert np.array_equal(codec_lines.decode(compressed), state)


@pytest.mark.parametrize("item_bytes", [16, 64])
@pytest.mark.parametrize("mode", ["ordinary", "mixed", "all_fallback"])
def test_buffer_accounting_cleanup_and_isolation(item_bytes, mode):
    readers = dict(backend.READERS)
    original_source = backend.SRC
    cpu = backend.CPUBackend(item_bytes)
    module = SimpleNamespace(be=cpu)
    compressed = codec_lines.encode(synthetic_state(item_bytes, mode), item_bytes, 10)
    method = CompLines(cpu, compressed, module=module)
    buffers = list(method.bufs)
    assert method.resident == compressed.nbytes == sum(buf.nbytes for buf in buffers)
    assert method.challenge_extra == 0
    assert len(buffers) == 2 + (compressed.n_fallback > 0)
    assert sum(
        method.extra[key] for key in ("items_bytes", "codebook_bytes", "raw_fallback_bytes")
    ) == compressed.nbytes
    assert len(source_sha256()) == 64
    method.close()
    method.close()
    assert not method.bufs
    assert all(buf._keep is None for buf in buffers)
    assert backend.READERS == readers
    assert backend.SRC == original_source


def test_reject_invalid_configuration():
    cpu = backend.CPUBackend(16)
    compressed = codec_lines.encode(np.zeros(16, np.uint8), 16)
    with pytest.raises(ValueError, match="GPU backend"):
        LinesModule(cpu)
    with pytest.raises(ValueError, match="stride"):
        CompLines(cpu, compressed, stride=32)
    with pytest.raises(ValueError, match="item_bytes"):
        CompLines(backend.CPUBackend(64), compressed)
    with pytest.raises(ValueError, match="another backend"):
        CompLines(cpu, compressed, module=SimpleNamespace(be=object()))


@pytest.fixture
def experiment_helpers(monkeypatch):
    """Import pure app helpers without installing Modal or contacting its service."""
    class LocalApp:
        def __init__(self, name):
            self.name = name

        def function(self, **options):
            return lambda function: function

        def local_entrypoint(self):
            return lambda function: function

    class LocalImage:
        @classmethod
        def from_registry(cls, *args, **kwargs):
            return cls()

        def pip_install(self, *args, **kwargs):
            return self

        def add_local_dir(self, *args, **kwargs):
            return self

    class LocalVolume:
        @classmethod
        def from_name(cls, *args, **kwargs):
            return cls()

    monkeypatch.setitem(
        sys.modules, "modal", SimpleNamespace(App=LocalApp, Image=LocalImage, Volume=LocalVolume),
    )
    path = Path(__file__).resolve().parents[1] / "experiments" / "codec_lines_app.py"
    specification = importlib.util.spec_from_file_location("isolated_codec_lines_app_test", path)
    module = importlib.util.module_from_spec(specification)
    original_path = list(sys.path)
    try:
        specification.loader.exec_module(module)
    finally:
        sys.path[:] = original_path
    return module


def make_cached_state(root, kind, versioned=True, truncated=False):
    from neumann.bench import PROFILES, state_cache_config

    stem = f"{kind}_Qwen--Qwen2.5-1.5B_18x2048"
    name = f"v2_{stem}_mb2_maxNone" if versioned else f"{stem}_maxNone"
    directory = root / name
    directory.mkdir()
    state = np.arange(256, dtype=np.uint8)
    np.save(directory / "x.npy", state)
    info = dict(
        model="Qwen/Qwen2.5-1.5B", dtype="bfloat16", sequences=18, seq_len=2048,
        truncated_prefix=truncated,
    )
    if versioned:
        info["state_cache_config"] = state_cache_config(kind, PROFILES["t4"])
    (directory / "info.json").write_text(json.dumps(info))
    return directory, state


@pytest.mark.parametrize("kind", ["weights", "kv"])
def test_cached_state_prefers_versioned_full_and_quick_native_prefix(
    experiment_helpers, tmp_path, monkeypatch, kind,
):
    legacy, _ = make_cached_state(tmp_path, kind, versioned=False)
    versioned, state = make_cached_state(tmp_path, kind)
    monkeypatch.setattr(experiment_helpers, "QUICK_STATE_BYTES", 128)
    loaded, info = experiment_helpers.load_cached_state(kind, True, tmp_path)
    assert np.array_equal(loaded, state[:128])
    assert isinstance(loaded, np.memmap)
    assert info["cache_path"] == str(versioned)
    assert info["truncated_prefix"] is True
    assert info["cached_full_bytes"] == state.size
    assert info["sha256"] == hashlib.sha256(state[:128]).hexdigest()
    full, full_info = experiment_helpers.load_cached_state(kind, False, tmp_path)
    assert np.array_equal(full, state)
    assert full_info["truncated_prefix"] is False
    assert full_info["truncation_limit_bytes"] is None
    # Invalid versioned metadata must not hide an otherwise valid old full cache.
    (versioned / "info.json").write_text("{}")
    _, fallback_info = experiment_helpers.load_cached_state(kind, False, tmp_path)
    assert fallback_info["cache_path"] == str(legacy)
    assert fallback_info["cache_format"] == "legacy"


def test_missing_or_truncated_cache_fails_without_building(experiment_helpers, tmp_path):
    with pytest.raises(FileNotFoundError, match="refusing to download/build"):
        experiment_helpers.load_cached_state("weights", True, tmp_path)
    make_cached_state(tmp_path, "weights", truncated=True)
    with pytest.raises(FileNotFoundError, match="untruncated"):
        experiment_helpers.load_cached_state("weights", False, tmp_path)
    with pytest.raises(ValueError, match="one state"):
        experiment_helpers.load_cached_state("weights,kv", True, tmp_path)


def test_h100_cache_requires_matching_profile(experiment_helpers, tmp_path):
    from neumann.bench import PROFILES, state_cache_config

    profile = PROFILES["h100"]
    directory = tmp_path / "v2_kv_Qwen--Qwen2.5-7B_36x2048_mb4_maxNone"
    directory.mkdir()
    state = np.arange(256, dtype=np.uint8)
    np.save(directory / "x.npy", state)
    info = dict(
        model=profile["model"], dtype="bfloat16",
        state_cache_config=state_cache_config("kv", profile),
    )
    (directory / "info.json").write_text(json.dumps(info))
    loaded, metadata = experiment_helpers.load_cached_state("kv", False, tmp_path, "h100")
    assert np.array_equal(loaded, state)
    assert metadata["model"] == profile["model"]
    with pytest.raises(FileNotFoundError):
        experiment_helpers.load_cached_state("kv", False, tmp_path, "t4")


def test_source_manifest_is_traceable(experiment_helpers):
    root = Path(__file__).resolve().parents[1]
    hashes = experiment_helpers.source_hashes(root)
    assert set(hashes) == set(experiment_helpers.SOURCE_FILES)
    assert all(len(digest) == 64 for digest in hashes.values())


def test_remote_result_uses_json_at_modal_boundary(experiment_helpers, monkeypatch):
    class VersionString(str):
        pass

    def fake_experiment(quick, kind, result, profile_name):
        result["env"]["torch"] = VersionString("test-version")

    monkeypatch.setattr(experiment_helpers.os, "chdir", lambda path: None)
    monkeypatch.setattr(sys, "path", list(sys.path))
    for name in ("NEUMANN_GIT_COMMIT", "NEUMANN_CACHE", "NEUMANN_REQUIRE_GPU"):
        monkeypatch.setenv(name, "")
    monkeypatch.setattr(experiment_helpers, "source_hashes", lambda root: {"test": "hash"})
    monkeypatch.setattr(experiment_helpers, "run_experiment", fake_experiment)
    encoded = experiment_helpers.experiment_remote(False, "kv", "commit", {"test": "hash"})
    assert isinstance(encoded, str)
    result = json.loads(encoded)
    assert result["run_status"] == "completed"
    assert result["env"]["torch"] == "test-version"


@pytest.mark.parametrize("family, runs", [("honest", 7), ("compress", 3)])
def test_experiment_sampling_policy(experiment_helpers, family, runs):
    class FakeMethod:
        parts = None
        stride = 4
        variant = "test"
        resident = 64
        challenge_extra = 0
        notes = "synthetic policy test"

        def __init__(self, name, family):
            self.name = name
            self.family = family
            self.be = SimpleNamespace(kind="cpu", item_bytes=64, block_for=lambda threads: 32)
            self.extra = {}
            self.calls = 0

        def prepare(self):
            pass

        def answer(self, nonce, chains, length):
            self.calls += 1
            return nonce

    method = FakeMethod("honest_layout" if family == "honest" else "compress_lines", family)
    honest = FakeMethod("honest", "honest")
    profile = dict(chains=[1], lengths=[1], warmup=0, warmup_s=0,
                   runs=3, honest_runs=7, max_seconds=10, honest_max_seconds=10)
    result = dict(
        states=[{"kind": "weights", "model": "test", "dtype": "bfloat16", "sha256": "a" * 64}],
        env={"gpu": "synthetic"}, records=[],
    )
    experiment_helpers.time_points(method, honest, np.zeros(64, np.uint8), profile, result)
    assert method.calls == honest.calls == runs
    assert result["records"][0]["timing_ms"]["n"] == runs
    assert result["records"][0]["n_checked"] == runs


@pytest.fixture(scope="module", params=[16, 64])
def gpu(request):
    required = os.environ.get("NEUMANN_REQUIRE_GPU") == "1"
    try:
        import cupy as cp
    except ImportError:
        if required:
            raise
        pytest.skip("CuPy is not installed")
    try:
        count = cp.cuda.runtime.getDeviceCount()
    except cp.cuda.runtime.CUDARuntimeError as error:
        if required or error.status not in (35, 100):
            raise
        pytest.skip(f"no CUDA driver/device: {error}")
    if count == 0:
        if required:
            raise RuntimeError("NEUMANN_REQUIRE_GPU=1 requires a CUDA device")
        pytest.skip("no CUDA device")
    # Nothing after availability detection is inside an exception-to-skip handler.
    return backend.GPUBackend(request.param)


@pytest.fixture(scope="module")
def lines_module(gpu):
    return LinesModule(gpu)


@pytest.mark.parametrize("stride", [1, 4])
@pytest.mark.parametrize("mode", ["ordinary", "mixed", "all_fallback"])
def test_exact_chains_nonces_partial_warps_and_repeated_answers(gpu, lines_module, stride, mode):
    readers = dict(backend.READERS)
    state = synthetic_state(gpu.item_bytes, mode)
    compressed = codec_lines.encode(state, gpu.item_bytes, 10)
    # Reorder raw storage: the reader must follow the stored index, not the line.
    if compressed.n_fallback:
        records = compressed.items.reshape(compressed.n_items, gpu.item_bytes * 3 // 4)
        fallback = (records[:, gpu.item_bytes // 2] & 15) == 15
        indices = np.arange(compressed.n_fallback, dtype="<u8")[::-1].copy()
        records[fallback, :8] = indices.view(np.uint8).reshape(-1, 8)
        raw = compressed.raw_lines.reshape(-1, gpu.item_bytes)
        compressed.raw_lines = raw[::-1].copy().reshape(-1)
    method = CompLines(gpu, compressed, stride=stride, module=lines_module)
    try:
        assert method.resident == compressed.nbytes
        for chains, length in [(0, 7), (1, 0), (1, 1), (7, 13), (9, 3), (33, 17), (257, 9)]:
            output = gpu.device(max(chains * 8, 8))
            try:
                for nonce in (0, 1, 0xFFFFFFFFFFFFFFFF, 0xDEADBEEFCAFEF00D):
                    expected, expected_chains = ref.challenge(
                        state, nonce, chains, length, gpu.item_bytes,
                    )
                    for _ in range(2):
                        method.prepare()
                        method.launch(nonce, chains, length, output.addr)
                        assert gpu.result() == expected
                        actual_chains = gpu.download(output, chains * 8).view(np.uint64)
                        assert np.array_equal(actual_chains, expected_chains)
            finally:
                output.close()
        assert backend.READERS == readers
    finally:
        method.close()


@pytest.mark.parametrize("mode", ["ordinary", "mixed", "all_fallback", "all_bits"])
def test_full_gpu_decode_and_constant_scratch_check(gpu, lines_module, mode):
    if mode == "all_bits":
        state = np.arange(65536, dtype="<u2").view(np.uint8)
    else:
        state = synthetic_state(gpu.item_bytes, mode)
    compressed = codec_lines.encode(state, gpu.item_bytes, block_shift=4)
    method = CompLines(gpu, compressed, module=lines_module)
    reference = gpu.device(state.nbytes)
    destination = gpu.device(state.nbytes)
    try:
        gpu.upload(reference, state)
        assert method.check_equal(reference)
        method.decompress(destination)
        assert np.array_equal(gpu.download(destination), state)
        corrupted = state[:1].copy() ^ np.uint8(1)
        for offset in (0, gpu.item_bytes - 1, state.size - 1):
            original = state[offset:offset + 1].copy()
            corrupted[:] = original ^ np.uint8(1)
            gpu.upload(reference, corrupted, offset)
            assert not method.check_equal(reference)
            gpu.upload(reference, original, offset)
            assert method.check_equal(reference)
        with pytest.raises(ValueError, match="too small"):
            method.decompress(SimpleNamespace(nbytes=state.nbytes - 1))
        with pytest.raises(ValueError, match="size differs"):
            method.check_equal(SimpleNamespace(nbytes=state.nbytes - 1))
    finally:
        destination.close()
        reference.close()
        method.close()


@pytest.mark.parametrize("stride", [1, 4])
def test_empty_state_without_reads(gpu, lines_module, stride):
    compressed = codec_lines.encode(np.empty(0, np.uint8), gpu.item_bytes)
    method = CompLines(gpu, compressed, stride=stride, module=lines_module)
    reference = gpu.device(0)
    try:
        assert method.resident == 0
        assert method.bufs == []
        assert method.check_equal(reference)
        for chains in (0, 1, 9, 33):
            method.prepare()
            expected, _ = ref.challenge(np.empty(0, np.uint8), 99, chains, 0, gpu.item_bytes)
            assert method.answer(99, chains, 0) == expected
        with pytest.raises(ValueError, match="empty"):
            method.answer(0, 1, 1)
    finally:
        reference.close()
        method.close()


@pytest.mark.parametrize("stride", [1, 4])
def test_lines_hybrid_tuning_and_timed_answers(gpu, lines_module, experiment_helpers, stride):
    from neumann import methods

    state = synthetic_state(gpu.item_bytes, "mixed")
    compressed = codec_lines.encode(state, gpu.item_bytes, 10)
    method = CompLines(gpu, compressed, stride=stride, module=lines_module)
    honest = methods.Honest(gpu, state)
    cpu = backend.CPUBackend(gpu.item_bytes)
    host = cpu.device(state.nbytes)
    cpu.upload(host, state)
    profile = dict(
        chains=[33], lengths=[3], hybrid_shares=[0.02, 0.5, 1.0],
        warmup=0, warmup_s=0, runs=5, honest_runs=5, max_seconds=10,
        honest_max_seconds=10, rewarm_ms=0,
    )
    result = dict(
        states=[{"kind": "weights", "model": "test", "dtype": "bfloat16", "sha256": "a" * 64}],
        env={"gpu": "test"}, records=[],
    )
    try:
        experiment_helpers.time_hybrid_points(method, honest, state, profile, result, cpu, host)
        assert len(result["records"]) == 1
        record = result["records"][0]
        assert record["y_matches_honest"]
        assert record["n_checked"] == 5
        assert len(record["share_scan_ms"]) == 3
    finally:
        host.close()
        honest.close()
        method.close()


def test_small_allocations_and_kernel_attributes(gpu, lines_module):
    state = np.zeros(gpu.item_bytes, dtype=np.uint8)
    compressed = codec_lines.encode(state, gpu.item_bytes)
    method = CompLines(gpu, compressed, module=lines_module)
    try:
        actual_buffer_bytes = sum(buf._keep.nbytes for buf in method.bufs)
        assert method.resident == actual_buffer_bytes
        assert method.extra["allocation_padding_bytes"] == actual_buffer_bytes - compressed.nbytes
        attributes = lines_module.kernel_info()
        assert set(attributes) == {
            "k_lines", "k_lines_q4", "k_lines_decompress", "k_lines_check",
        }
        assert all(info["num_regs"] >= 0 for info in attributes.values())
    finally:
        method.close()


def test_raw_index_has_full_64_bits_without_unaligned_load(gpu):
    source = backend.SRC + CUDA + r"""
extern "C" __global__ void test_lines_index(u64 records, u64 output) {
  CompLinesReader reader;
  u32 index = threadIdx.x;
  ((u64*)output)[index] = reader.raw_index((const u32*)records + index * REC_U32);
}
"""
    cp = gpu.cp
    module = cp.RawModule(
        code=source, options=("--std=c++17", f"-DITEM_U64={gpu.item_bytes // 8}"),
    )
    kernel = module.get_function("test_lines_index")
    expected = np.array([0, 1, 0x100000000, 0x12345678ABCDEF01, 0xFFFFFFFFFFFFFFFF], dtype="<u8")
    records = np.zeros((expected.size, gpu.item_bytes * 3 // 4), dtype=np.uint8)
    records[:, :8] = expected.view(np.uint8).reshape(-1, 8)
    uploaded = cp.asarray(records)
    output = cp.empty(expected.size, dtype=cp.uint64)
    kernel(
        (1,), (expected.size,),
        (np.uint64(uploaded.data.ptr), np.uint64(output.data.ptr)),
    )
    assert np.array_equal(output.get(), expected)
