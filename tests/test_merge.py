import json

import pytest

from neumann.merge import merge


def write_shard(directory, filename, shard_name, rounds, **updates):
    result = {
        "schema_version": 2, "profile": "t4", "run_id": filename, "shard": shard_name,
        "run_status": "completed", "phases": ["mask"],
        "env": {"gpu": "test", "git_commit": "test"},
        "config": {"methods": [], "mask_rounds": rounds, "item_bytes": 64},
        "states": [], "records": [],
    }
    result.update(updates)
    path = directory / (filename + ".json")
    path.write_text(json.dumps(result))
    return path


def test_repairs_replace_whole_shards_only_when_requested(tmp_path):
    original = write_shard(tmp_path, "original", "weights-mask-lo", [1])
    repair = write_shard(tmp_path, "repair", "weights-mask-lo", [1, 4])
    with pytest.raises(ValueError, match="duplicate shard"):
        merge([original, repair])
    result = merge([original, repair], replace_shards=True)
    assert result["sharded"]["n"] == 1
    assert result["env"]["shards"][0]["run_id"] == "repair"
    assert result["config"]["mask_rounds"] == [1, 4]
    assert result["run_status"] == "incomplete_or_legacy"
    assert result["execution_status"] == "completed"


def test_merged_mask_configuration_is_union_of_shards(tmp_path):
    low = write_shard(tmp_path, "low", "weights-mask-lo", [1, 4])
    high = write_shard(tmp_path, "high", "weights-mask-hi", [16, 64])
    result = merge([low, high])
    assert result["config"]["mask_rounds"] == [1, 4, 16, 64]
    assert result["env"]["shards"][1]["config"]["mask_rounds"] == [16, 64]


def state_info(**updates):
    state = {"kind": "kv", "bytes": 1024, "model": "test-model", "dtype": "bfloat16"}
    state.update(updates)
    return state


def test_hash_mismatch_reports_sources_and_preserves_records(tmp_path):
    paths = []
    for name, digest in (("first", "a" * 64), ("second", "b" * 64)):
        paths.append(write_shard(
            tmp_path, name, name, [1],
            states=[state_info(sha256=digest)],
            records=[{"method": "gather_ceiling", "state_kind": "kv", "notes": name}],
        ))
    result = merge(paths)
    consistency = result["sharded"]["consistency"]["states"]["kv"]
    assert consistency["sha256"] == "mismatched"
    assert consistency["identity"] == "mismatched"
    assert len(result["errors"]) == 1
    error = result["errors"][0]
    assert error["what"] == "merge"
    assert error["field"] == "sha256"
    assert error["state_kind"] == "kv"
    assert error["sources"] == [
        {"shard": "first", "value": "a" * 64},
        {"shard": "second", "value": "b" * 64},
    ]
    assert [(record["shard"], record["notes"]) for record in result["records"]] == [
        ("first", "first"), ("second", "second"),
    ]
    assert result["env"]["shards"][1]["states"] == [state_info(sha256="b" * 64)]


@pytest.mark.parametrize(
    "hashes, hash_status, identity",
    [
        ([None, None], "unknown", "unknown"),
        (["a" * 64, None], "unknown", "unknown"),
        (["a" * 64, "a" * 64], "matching", "matching"),
        (["a" * 64, "a" * 64, None], "matching", "unknown"),
        (["a" * 64, "b" * 64, None], "mismatched", "mismatched"),
    ],
)
def test_hash_provenance_including_legacy_shards(tmp_path, hashes, hash_status, identity):
    paths = []
    for index, digest in enumerate(hashes):
        state = state_info()
        if digest is not None:
            state["sha256"] = digest
        name = f"shard-{index}"
        paths.append(write_shard(tmp_path, name, name, [1], states=[state]))
    result = merge(paths)
    consistency = result["sharded"]["consistency"]["states"]["kv"]
    assert consistency["sha256"] == hash_status
    assert consistency["identity"] == identity
    assert consistency["shards_with_hash"] == [
        f"shard-{index}" for index, digest in enumerate(hashes) if digest is not None
    ]
    assert consistency["shards_without_hash"] == [
        f"shard-{index}" for index, digest in enumerate(hashes) if digest is None
    ]
    assert bool(result["errors"]) == (hash_status == "mismatched")


@pytest.mark.parametrize("field, value", [("bytes", 2048), ("model", "other-model"), ("dtype", "float32")])
def test_incompatible_state_metadata(tmp_path, field, value):
    first = write_shard(tmp_path, "first", "first", [1], states=[state_info()])
    second = write_shard(tmp_path, "second", "second", [4], states=[state_info(**{field: value})])
    result = merge([first, second])
    assert result["sharded"]["consistency"]["states"]["kv"][field] is False
    assert len(result["errors"]) == 1
    assert result["errors"][0]["field"] == field
    assert result["errors"][0]["state_kind"] == "kv"
    assert result["env"]["shards"][1]["states"][0][field] == value


@pytest.mark.parametrize(
    "field, updates",
    [
        ("schema_version", {"schema_version": 3}),
        ("profile", {"profile": "h100"}),
        ("quick", {"quick": True}),
        ("item_bytes", {"config": {"methods": [], "mask_rounds": [4], "item_bytes": 128}}),
    ],
)
def test_incompatible_run_metadata(tmp_path, field, updates):
    first = write_shard(tmp_path, "first", "first", [1])
    second = write_shard(tmp_path, "second", "second", [4], **updates)
    result = merge([first, second])
    assert result["sharded"]["consistency"][field] is False
    assert len(result["errors"]) == 1
    error = result["errors"][0]
    assert error["field"] == field
    assert error["sources"][1]["shard"] == "second"
    assert field in error["error"]


def test_different_state_kinds_and_shard_work_are_compatible(tmp_path):
    first = write_shard(
        tmp_path, "first", "first", [1], states=[state_info()],
        config={"methods": ["honest"], "mask_rounds": [1], "item_bytes": 64},
    )
    second = write_shard(
        tmp_path, "second", "second", [4], phases=["sweep"],
        states=[state_info(kind="weights", model="other-model", bytes=2048)],
        config={"methods": ["compress_perread"], "mask_rounds": [4], "item_bytes": 64},
    )
    result = merge([first, second])
    assert result["errors"] == []
    assert result["config"]["methods"] == ["compress_perread", "honest"]
    assert result["phases"] == ["mask", "sweep"]
    assert set(result["sharded"]["consistency"]["states"]) == {"kv", "weights"}


def test_replaced_shard_does_not_affect_provenance(tmp_path):
    original = write_shard(
        tmp_path, "original", "same-shard", [1], profile="h100",
        states=[state_info(sha256="a" * 64)],
    )
    repair = write_shard(
        tmp_path, "repair", "same-shard", [1], states=[state_info(sha256="b" * 64)],
    )
    other = write_shard(
        tmp_path, "other", "other-shard", [4], states=[state_info(sha256="b" * 64)],
    )
    result = merge([original, other, repair], replace_shards=True)
    assert result["errors"] == []
    assert result["sharded"]["consistency"]["states"]["kv"]["identity"] == "matching"
    assert result["states"][0]["sha256"] == "b" * 64


def test_different_mask_seeds_block_combined_analysis(tmp_path):
    paths = []
    for name, seed in (("first", 1), ("second", 2)):
        paths.append(write_shard(
            tmp_path, name, name, [1], states=[state_info(sha256="a" * 64)],
            config={"methods": [], "mask_rounds": [1], "item_bytes": 64, "mask_seed": seed},
            records=[{"method": "gather_ceiling", "state_kind": "kv", "mask_rounds": 1}],
        ))
    result = merge(paths)
    assert result["sharded"]["consistency"]["mask_seed"] is False
    assert result["sharded"]["analysis_compatible"] is False
    assert result["execution_status"] == "completed_with_errors"
    assert result["publication_eligible"] is False
    assert any(error.get("field") == "mask_seed" for error in result["errors"])


def test_result_save_is_atomic_and_legacy_cannot_publish(tmp_path, monkeypatch):
    from neumann import merge as merge_module

    shard = write_shard(tmp_path, "input", "weights-honest", [1])
    output = tmp_path / "output"
    replacements = []
    original_replace = type(output).replace

    def replace(path, target):
        replacements.append((path, target))
        return original_replace(path, target)

    monkeypatch.setattr(type(output), "replace", replace)
    monkeypatch.setattr(merge_module.report, "plots", lambda result, directory: [])
    merge_module.main([str(shard), "--out", str(output)])
    results = list(output.glob("*.json"))
    assert len(results) == 1
    assert replacements == [(results[0].with_suffix(".tmp"), results[0])]
    assert json.loads(results[0].read_text())["publication_eligible"] is False
    assert not (output / "latest.json").exists()
    assert not list(output.glob("*.tmp"))


def test_eligible_latest_is_replaced_atomically(tmp_path, monkeypatch):
    from neumann import merge as merge_module

    output = tmp_path / "output"
    output.mkdir()
    latest = output / "latest.json"
    latest.write_text('{"old": true}')
    replacements = []
    original_replace = type(output).replace

    def replace(path, target):
        if target == latest:
            assert json.loads(latest.read_text()) == {"old": True}
        replacements.append((path, target))
        return original_replace(path, target)

    result = {"run_id": "saved", "publication_eligible": True, "errors": []}
    monkeypatch.setattr(type(output), "replace", replace)
    monkeypatch.setattr(merge_module, "merge", lambda *args, **kwargs: result)
    monkeypatch.setattr(merge_module.report, "plots", lambda *args: [])
    monkeypatch.setattr(merge_module.report, "summary", lambda *args: "test")
    merge_module.main(["unused-input", "--out", str(output)])
    assert json.loads(latest.read_text()) == result
    assert replacements[-1] == (output / "saved_latest.tmp", latest)
    assert not list(output.glob("*.tmp"))
