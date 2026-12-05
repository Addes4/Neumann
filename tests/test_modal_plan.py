"""Exercise local orchestration helpers without importing Modal or contacting its service."""

import ast
import json
import shlex
from pathlib import Path
from types import SimpleNamespace

import pytest

from tests.test_audit import complete_shard, group_manifest


@pytest.fixture
def helpers():
    path = Path(__file__).resolve().parents[1] / "modal_app.py"
    tree = ast.parse(path.read_text())
    names = {"_merge", "_download_group", "_sweep_methods", "shard_plan", "sweep_manifest"}
    selected = []
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in names:
            selected.append(node)
        elif isinstance(node, ast.Assign) and any(isinstance(target, ast.Name) and target.id == "FAMILIES"
                                                for target in node.targets):
            selected.append(node)
    namespace = {"__file__": str(path), "Path": Path, "json": json, "shlex": shlex, "LOCAL_PY": "python"}
    exec(compile(ast.Module(body=selected, type_ignores=[]), str(path), "exec"), namespace)
    return namespace


def test_plan_preserves_cooperative_families(helpers):
    plan = dict(helpers["shard_plan"]("kv,weights", False))
    assert "compress_cooperative" in plan["kv-compress"]
    assert "hybrid_compress_cooperative" in plan["weights-cpu"]
    assert "--phases calib,sweep,recompute" in plan["kv-honest"]
    assert "weights-mask-hi" in plan
    quick = dict(helpers["shard_plan"]("kv", True))
    assert "kv-mask-hi" not in quick


@pytest.mark.parametrize("states,only", [("kv,bogus", ""), ("kv,kv", ""), ("kv", "typo")])
def test_bad_plan_fails_before_launch(helpers, states, only):
    with pytest.raises(ValueError):
        helpers["shard_plan"](states, False, only)


@pytest.mark.parametrize("overrides", [
    {"quick": True}, {"only": "offload"}, {"states": "kv"}, {"no_latest": True},
    {"gpu": "H100", "profile": "h100"},
])
def test_restricted_groups_cannot_publish_when_pulled(helpers, overrides):
    options = dict(group="group", states="kv,weights", commit="source", gpu="T4", profile="t4",
                   quick=False, only="", no_latest=False)
    options.update(overrides)
    plan = helpers["shard_plan"](options["states"], options["quick"], options["only"])
    manifest = helpers["sweep_manifest"](plan=plan, **options)
    assert manifest["latest_eligible"] is False
    assert manifest["planned_shards"] == [name for name, _ in plan]
    assert manifest["shard_states"][plan[0][0]] == [plan[0][0].split("-")[0]]


def test_whole_headline_plan_is_eligible(helpers):
    plan = helpers["shard_plan"]("kv,weights", False)
    manifest = helpers["sweep_manifest"]("group", plan, "kv,weights", "source", "T4", "t4", False)
    assert manifest["latest_eligible"] is True


def test_only_filter_limits_requested_states_to_planned_work(helpers):
    plan = helpers["shard_plan"]("kv,weights", False, "weights-compress")
    manifest = helpers["sweep_manifest"](
        "group", plan, "kv,weights", "source", "T4", "t4", False, only="weights-compress"
    )
    assert manifest["requested_states"] == ["weights"]
    assert manifest["state_filter"] == ["kv", "weights"]
    assert manifest["latest_eligible"] is False


@pytest.mark.parametrize("complete,known,eligible", [(False, True, True), (True, False, True),
                                                   (True, True, False), (True, True, True)])
def test_merge_requires_complete_known_eligible_manifest(helpers, tmp_path, complete, known, eligible):
    results = [complete_shard()]
    if complete:
        results.append(complete_shard("kv-honest", "kv"))
    paths = []
    for result in results:
        path = tmp_path / f"{result['shard']}.json"
        path.write_text(json.dumps(result))
        paths.append(path)
    manifest_path = None
    if known:
        manifest = group_manifest()
        manifest["latest_eligible"] = eligible
        manifest_path = tmp_path / "manifest.json"
        manifest_path.write_text(json.dumps(manifest))
    commands = []
    helpers["subprocess"] = SimpleNamespace(run=lambda command, **kwargs: commands.append(command))
    helpers["_merge"](paths, tmp_path, latest=True, manifest_path=manifest_path)
    assert ("--no-latest" not in commands[0]) == (complete and known and eligible)
    assert ("--manifest" in commands[0]) == known
    report = json.loads((tmp_path / "group_audit.json").read_text())
    assert report["ok"] == (complete and known)


def test_download_keeps_manifest_separate_and_does_not_reuse_stale_files(helpers, tmp_path):
    contents = {
        "/group/manifest.json": b'{"manifest_version": 1}',
        "/group/kv-honest/run.json": b'{"shard": "kv-honest"}',
        "/group/kv-honest/latest.json": b"ignore",
    }
    (tmp_path / "stale.json").write_text("{}")
    helpers["results_vol"] = SimpleNamespace(
        listdir=lambda *args, **kwargs: [SimpleNamespace(path=path) for path in contents],
        read_file=lambda path: [contents[path]],
    )
    paths, manifest_path = helpers["_download_group"]("group", tmp_path)
    assert paths == [tmp_path / "run.json"]
    assert manifest_path == tmp_path / "manifest.json"
    del contents["/group/manifest.json"]
    paths, manifest_path = helpers["_download_group"]("group", tmp_path)
    assert manifest_path is None
