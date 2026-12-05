import copy

import pytest

from neumann.bench import stats
from neumann.redteam_report import validate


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
