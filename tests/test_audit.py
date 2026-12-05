from neumann.audit import audit


def result_with_records(records):
    return {
        "run_id": "test",
        "env": {"backend": "gpu", "gpu_sm_count": 1, "gpu_max_threads_per_sm": 64},
        "states": [{"kind": "weights"}],
        "phases": ["sweep"],
        "config": {
            "chains": [2], "lengths": [16], "item_bytes": 64, "methods": ["honest"],
        },
        "records": records,
    }


def test_missing_layout_detected_even_without_errors():
    result = result_with_records([])
    report = audit(result)
    assert not report["ok"]
    assert len(report["missing"]) == 2


def test_complete_coverage_and_wrong_answer():
    records = [
        {"method": "honest", "state_kind": "weights", "chains": 2, "chain_length": 16,
         "stride": stride, "y_matches_honest": True}
        for stride in (1, 4)
    ]
    result = result_with_records(records)
    assert audit(result)["ok"]
    records[0]["y_matches_honest"] = False
    assert not audit(result)["ok"]


def test_running_shard_is_not_complete_even_with_all_records():
    result = result_with_records([
        {"method": "honest", "state_kind": "weights", "chains": 2, "chain_length": 16,
         "stride": stride, "y_matches_honest": True}
        for stride in (1, 4)
    ])
    result["run_status"] = "running"
    assert not audit(result)["ok"]
