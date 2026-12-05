import copy
import json

import pytest

from neumann.bench import stats
from neumann.redteam_report import render, validate


def saved_result():
    samples = [
        dict(nonce="0000000000000001", answer="0000000000000003", response_ms=1.0,
             paired_honest_answer="0000000000000003", paired_answer_matches=True),
        dict(nonce="0000000000000002", answer="0000000000000004", response_ms=2.0,
             paired_honest_answer="0000000000000004", paired_answer_matches=True),
    ]
    record = dict(
        method="redteam_partial_compress", state_kind="kv", y_matches_honest=True,
        samples=samples, timing_ms=stats([1.0, 2.0]),
        gpu_mem_resident_bytes=96, gpu_mem_freed_bytes=32,
        raw_prefix_bytes=64, honest_fraction=0.5, compressed_suffix_bytes=32,
    )
    return dict(
        run_status="completed", records=[record],
        states=[dict(kind="kv", bytes=128)],
    )


def test_saved_samples_and_memory_audit():
    validate(saved_result())


@pytest.mark.parametrize("error", ["answer", "nonce", "timing", "resident", "prefix", "status"])
def test_saved_audit_rejects_changes(error):
    result = copy.deepcopy(saved_result())
    record = result["records"][0]
    if error == "answer":
        record["samples"][0]["answer"] = "0000000000000000"
    elif error == "nonce":
        record["samples"][0]["nonce"] = record["samples"][1]["nonce"]
    elif error == "timing":
        record["timing_ms"]["p5"] += 0.01
    elif error == "resident":
        record["gpu_mem_resident_bytes"] += 1
    elif error == "prefix":
        record["raw_prefix_bytes"] += 64
    else:
        result["run_status"] = "running"
    with pytest.raises(AssertionError):
        validate(result)


def test_report_uses_pre_attack_deadline_and_separates_quantiles(tmp_path):
    result = saved_result()
    result.update(quick=False, env=dict(gpu="test", git_commit="test", gpu_uuid="test"))
    record = result["records"][0]
    record.update(
        variant="test", stride=4, chains=33, chain_length=17, mask_rounds=1,
        gpu_mem_freed_fraction=0.25,
    )
    honest = copy.deepcopy(record)
    honest.update(
        method="honest", gpu_mem_resident_bytes=128, gpu_mem_freed_bytes=0,
        gpu_mem_freed_fraction=0.0, honest_fraction=None,
    )
    del honest["raw_prefix_bytes"]
    del honest["compressed_suffix_bytes"]
    honest["samples"] = [
        dict(nonce=f"{index:016x}", answer="0000000000000003", response_ms=1.8)
        for index in range(100, 200)
    ]
    honest["timing_ms"] = stats([1.8] * 100)
    after = copy.deepcopy(honest)
    after["baseline_phase"] = "post"
    after["samples"] = [
        dict(nonce=f"{index:016x}", answer="0000000000000003", response_ms=0.1)
        for index in range(200, 300)
    ]
    after["timing_ms"] = stats([0.1] * 100)
    result["records"] += [honest, after]
    path = tmp_path / "saved.json"
    path.write_text(json.dumps(result))
    markdown = render(path)
    assert "| 1.800000 | yes | no | 1/2 |" in markdown
    assert "Post-attack honest checks" in markdown
