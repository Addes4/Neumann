import copy
import json

import numpy as np
import pytest

from neumann import ref
from neumann.backend import CPUBackend
from neumann.masked_partial import save_result, validate_method
from neumann.methods import Honest, MaskedPartialOffload
from neumann.bench import stats
from scripts.report_masked_partial import audit_result, build_report, bundle_results, deadline_baseline


@pytest.mark.parametrize("rounds", [0, 1, 4])
@pytest.mark.parametrize("share", [0.0, 0.001, 0.0025, 0.01, 1.0])
def test_masked_partial_exact_answers(rounds, share):
    backend = CPUBackend(64)
    state = np.random.default_rng(42).integers(0, 256, 64 * 10001, dtype=np.uint8)
    masked = state.copy()
    if rounds:
        backend.mask_apply(masked.ctypes.data, masked.size // 4, 1234, rounds)
        assert np.array_equal(masked, ref.apply_mask(state, 1234, rounds))
    honest = Honest(backend, state, 1234, rounds)
    attack = MaskedPartialOffload(backend, masked, share, rounds)
    try:
        checks = validate_method(attack, honest, masked, 257, 32)
        assert all(check["ok"] for check in checks)
        assert attack.mask_rounds == rounds
        assert attack.resident == round((state.size // 64) * (1 - share)) * 64
        assert attack.name == "partial_offload"
    finally:
        attack.close()
        honest.close()


def test_save_does_not_publish_latest(tmp_path):
    path = tmp_path / "target.json"
    save_result({"records": []}, path)
    assert path.exists()
    assert not (tmp_path / "latest.json").exists()


def sample_result():
    samples = [dict(nonce=f"{index:016x}", response_ms=1.0) for index in range(100)]
    honest = dict(method="honest", state_kind="kv", mask_rounds=1, chains=8, stride=1,
                  regime="latency", chain_length=32,
                  y_matches_honest=True, samples=samples, timing_ms=stats([1.0] * 100),
                  source_state_sha256="source", gpu_uuid=None)
    attack_samples = [
        dict(nonce=f"{index + 100:016x}", response_ms=1.1, paired_honest_ms=1.0,
             paired_difference_ms=0.1, paired_answer_matches=True, answer="1234",
             paired_honest_answer="1234") for index in range(100)]
    attack = dict(honest, method="partial_offload", host_fraction=0.001,
                  gpu_mem_freed_fraction=0.001, samples=attack_samples,
                  timing_ms=stats([1.1] * 100), honest_paired_ms=stats([1.0] * 100),
                  extra_ms_paired=stats([0.1] * 100), n_checked=100)
    return dict(run_status="completed", run_id="test", quick=True,
                errors=[], records=[honest, attack], correctness=[],
                states=[dict(kind="kv", bytes=640000, sha256="source", n_items=10000)],
                config=dict(chains=["8"], mask_rounds=[1], host_fractions=[0.001]),
                env=dict(backend="cpu", gpu="CPU test"))


def test_result_audit_accepts_exact_grid():
    audit_result(sample_result())


def test_zero_share_control_can_set_tighter_honest_deadline():
    result = sample_result()
    control = dict(result["records"][1], host_fraction=0.0, gpu_mem_freed_bytes=0,
                   timing_ms=stats([0.9] * 100))
    assert deadline_baseline([*result["records"], control]) is control
    control["host_fraction"] = 0.001
    assert deadline_baseline([*result["records"], control]) is result["records"][0]


def test_bundle_rejects_duplicate_state_sources(tmp_path):
    result = sample_result()
    result.update(run_id="test", profile="cpu", quick=True, compression=[], skipped=[])
    result["env"].update(gpu="CPU test", gpu_uuid=None)
    first = tmp_path / "first.json"
    second = tmp_path / "second.json"
    first.write_text(json.dumps(result))
    second.write_text(json.dumps(copy.deepcopy(result)))
    with pytest.raises(AssertionError, match="duplicate states"):
        bundle_results([first, second], tmp_path / "bundle.json")


def test_bundle_preserves_per_state_gpu_identity(tmp_path):
    paths = []
    for kind in ("kv", "weights"):
        result = sample_result()
        result.update(run_id=kind, profile="cpu", quick=True, compression=[], skipped=[])
        result["env"].update(gpu="CPU test", gpu_uuid=kind)
        result["states"][0]["kind"] = kind
        for record in result["records"]:
            record.update(state_kind=kind, gpu_uuid=kind)
            if kind == "weights":
                for sample in record["samples"]:
                    sample["nonce"] = f"{int(sample['nonce'], 16) + 1000:016x}"
        path = tmp_path / f"{kind}.json"
        path.write_text(json.dumps(result))
        paths.append(path)
    output = bundle_results(paths, tmp_path / "bundle.json")
    bundle = json.loads(output.read_text())
    audit_result(bundle)
    assert {record["gpu_uuid"] for record in bundle["records"]} == {"kv", "weights"}
    assert len(bundle["source_sha256"]) == 2
    assert bundle["analysis"]["analysis_compatible"]
    assert bundle["targeted_audit"]["ok"]
    assert not bundle["publication_eligible"]


def test_report_distinguishes_independent_repeats(tmp_path):
    paths = []
    for run_id in ("first", "repeat"):
        result = sample_result()
        result["run_id"] = run_id
        path = tmp_path / f"{run_id}.json"
        path.write_text(json.dumps(result))
        paths.append(path)
    report = build_report(paths)
    assert "| run 1 | kv |" in report
    assert "| run 2 | kv |" in report
    assert "pooled with the first run" in report
    assert "D + 0.05 ms: **none**" in report
    assert "D + 0.5 ms: **0.1%**" in report


@pytest.mark.parametrize("failure", ["quantile", "pair", "grid", "nonce", "source"])
def test_result_audit_rejects_bad_evidence(failure):
    result = sample_result()
    attack = result["records"][1]
    if failure == "quantile":
        attack["timing_ms"]["p95"] = 2.0
    elif failure == "pair":
        attack["samples"][0]["paired_honest_answer"] = "bad"
    elif failure == "grid":
        result["config"]["host_fractions"].append(0.01)
    elif failure == "nonce":
        attack["samples"][0]["nonce"] = result["records"][0]["samples"][0]["nonce"]
    else:
        attack["source_state_sha256"] = "different"
    with pytest.raises(AssertionError):
        audit_result(result)
