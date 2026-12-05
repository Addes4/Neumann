import json

import pytest

from neumann.merge import merge


def write_shard(directory, filename, shard_name, rounds):
    result = {
        "schema_version": 2, "profile": "t4", "run_id": filename, "shard": shard_name,
        "run_status": "completed", "phases": ["mask"],
        "env": {"gpu": "test", "git_commit": "test"},
        "config": {"methods": [], "mask_rounds": rounds},
        "states": [], "records": [],
    }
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
    assert result["run_status"] == "completed"


def test_merged_mask_configuration_is_union_of_shards(tmp_path):
    low = write_shard(tmp_path, "low", "weights-mask-lo", [1, 4])
    high = write_shard(tmp_path, "high", "weights-mask-hi", [16, 64])
    result = merge([low, high])
    assert result["config"]["mask_rounds"] == [1, 4, 16, 64]
    assert result["env"]["shards"][1]["config"]["mask_rounds"] == [16, 64]
