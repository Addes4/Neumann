import copy

import pytest

from neumann.audit import audit, audit_group, audit_samples, expected_keys, main


def sampled_record():
    from neumann.bench import stats

    values = [1.0, 2.0, 3.0, 4.0, 8.0]
    return {
        "timing_ms": stats(values),
        "samples": [
            {"nonce": f"{index:016x}", "answer": f"{index:016x}", "response_ms": value,
             "paired_honest_answer": None}
            for index, value in enumerate(values)
        ],
    }


def test_raw_samples_reproduce_saved_quantiles():
    assert audit_samples(sampled_record()) == []


def test_raw_sample_corruption_is_detected():
    record = sampled_record()
    record["samples"][-1]["response_ms"] = 9.0
    assert any("differs from raw" in error for error in audit_samples(record))
    record = sampled_record()
    record["samples"][1]["nonce"] = record["samples"][0]["nonce"]
    assert "repeated timed nonce within a point" in audit_samples(record)


def test_raw_pair_mismatch_cannot_hide_behind_summary_flag():
    record = sampled_record()
    record["samples"][0]["paired_honest_answer"] = "ffffffffffffffff"
    record["samples"][0]["paired_answer_matches"] = True
    assert "paired raw answer mismatch" in audit_samples(record)


def test_explicit_experimental_layout_coverage():
    result = result_with_records([
        {"method": "compress_lines_cooperative", "state_kind": "weights", "chains": 2,
         "chain_length": 16, "stride": 4, "y_matches_honest": True},
    ])
    result["config"]["methods"] = ["compress_lines_cooperative"]
    result["config"]["method_strides"] = {"compress_lines_cooperative": [4]}
    assert audit(result)["ok"]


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


def complete_shard(name="weights-honest", kind="weights"):
    result = result_with_records([
        {"method": "honest", "state_kind": kind, "chains": 2, "chain_length": 16,
         "stride": stride, "y_matches_honest": True}
        for stride in (1, 4)
    ])
    result.update(shard=name, profile="t4", quick=False, run_status="completed", requested_states=[kind])
    result["states"] = [{"kind": kind}]
    result["env"]["git_commit"] = "source"
    return result


def group_manifest():
    return {
        "manifest_version": 1, "group": "test-group", "requested_states": ["kv", "weights"],
        "planned_shards": ["kv-honest", "weights-honest"],
        "shard_states": {"kv-honest": ["kv"], "weights-honest": ["weights"]},
        "source_commit": "source", "profile": "t4", "quick": False, "gpu": "T4",
        "only": "", "no_latest": False, "latest_eligible": True,
    }


def test_missing_requested_state_detected_in_legacy_shard_audit():
    result = complete_shard()
    result["requested_states"] = ["kv", "weights"]
    report = audit(result)
    assert report["missing_states"] == ["kv"]
    assert not report["ok"]


def test_group_detects_entire_missing_shard_and_state():
    report = audit_group([complete_shard()], group_manifest())
    assert report["missing_shards"] == ["kv-honest"]
    assert report["missing_states"] == ["kv"]
    assert not report["ok"]


def test_group_is_complete_only_with_every_planned_shard():
    results = [complete_shard(), complete_shard("kv-honest", "kv")]
    assert audit_group(results, group_manifest())["ok"]


@pytest.mark.parametrize("status", [None, "running", "completed_with_errors", "failed"])
def test_group_requires_explicit_completed_status(status):
    result = complete_shard()
    result["run_status"] = status
    report = audit_group([result, complete_shard("kv-honest", "kv")], group_manifest())
    assert not report["ok"]
    assert report["errors"]


def test_group_audits_records_errors_and_correctness():
    results = [complete_shard(), complete_shard("kv-honest", "kv")]
    for field, value in [
        ("records", []),
        ("errors", [{"error": "failed state"}]),
        ("correctness", [{"checks": [{"ok": False}]}]),
    ]:
        broken = copy.deepcopy(results)
        broken[0][field] = value
        assert not audit_group(broken, group_manifest())["ok"]


def test_group_rejects_unknown_manifest_and_unexpected_or_duplicate_shards():
    results = [complete_shard(), complete_shard("kv-honest", "kv")]
    assert not audit_group(results)["ok"]
    manifest = group_manifest()
    manifest["manifest_version"] = 999
    assert not audit_group(results, manifest)["ok"]
    assert not audit_group(results + [complete_shard("weights-other")], group_manifest())["ok"]
    assert not audit_group(results + [complete_shard()], group_manifest())["ok"]


@pytest.mark.parametrize("field,value", [("profile", "h100"), ("quick", True)])
def test_group_rejects_manifest_provenance_mismatch(field, value):
    result = complete_shard()
    result[field] = value
    assert not audit_group([result, complete_shard("kv-honest", "kv")], group_manifest())["ok"]


def test_group_rejects_wrong_commit_and_per_shard_states():
    result = complete_shard()
    result["env"]["git_commit"] = "different"
    assert not audit_group([result, complete_shard("kv-honest", "kv")], group_manifest())["ok"]
    result = complete_shard("kv-honest", "weights")
    assert not audit_group([complete_shard(), result], group_manifest())["ok"]


@pytest.mark.parametrize("restriction", [
    {"quick": True}, {"only": "offload"}, {"no_latest": True}, {"gpu": "H100"}, {"profile": "h100"},
])
def test_group_latest_gate_cannot_be_overridden_by_eligibility_flag(restriction):
    manifest = group_manifest()
    manifest.update(restriction)
    report = audit_group([], manifest)
    assert not report["latest_eligible"]


def test_group_malformed_shard_is_an_explicit_failure():
    results = [complete_shard(), {"shard": "kv-honest", "states": None, "run_status": "completed"}]
    report = audit_group(results, group_manifest())
    assert not report["ok"]
    assert report["errors"]


def test_manifest_only_cli_reports_all_shards_missing(tmp_path, monkeypatch):
    import json

    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps(group_manifest()))
    output = tmp_path / "audit.json"
    monkeypatch.setattr("sys.argv", ["audit", "--manifest", str(manifest_path), "--out", str(output)])
    with pytest.raises(SystemExit, match="1"):
        main()
    report = json.loads(output.read_text())
    assert report["missing_shards"] == ["kv-honest", "weights-honest"]
    assert not report["ok"]


@pytest.mark.parametrize("backend,item_bytes", [("cpu", 64), ("gpu", 64), ("gpu", 32)])
def test_masked_host_attacks_expected_for_all_chains_and_rounds(backend, item_bytes):
    result = result_with_records([])
    result["env"]["backend"] = backend
    result["phases"] = ["mask"]
    result["config"].update(chains=[1, 2], mask_rounds=[1, 4], partial_length=16,
                            masked_host_attacks=True, cooperative_decode=True, item_bytes=item_bytes)
    expected = expected_keys(result)
    for chains in (1, 2):
        for rounds in (1, 4):
            assert ("mask_cpu_compute", "weights", chains, 16, 1, None, None, rounds) in expected
            if backend == "gpu":
                layouts = [1, 4] if item_bytes == 64 else [1]
                for stride in layouts:
                    assert ("mask_offload_zerocopy", "weights", chains, 16, stride, None, None, rounds) in expected
                stride = 4 if item_bytes == 64 else 1
                assert ("mask_regen_gpu_bulk", "weights", chains, 16, stride, None, None, rounds) in expected
            else:
                assert not any(key[0] in ("mask_offload_zerocopy", "mask_regen_gpu_bulk") for key in expected)
    if backend == "gpu" and item_bytes == 64:
        assert ("mask_regen_cooperative", "weights", 1, 16, 4, None, None, 1) in expected
    del result["config"]["masked_host_attacks"]
    legacy = expected_keys(result)
    assert not any(key[0] in ("mask_cpu_compute", "mask_offload_zerocopy", "mask_regen_gpu_bulk") for key in legacy)
