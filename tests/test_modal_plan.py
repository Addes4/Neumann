"""Exercise local orchestration helpers without importing Modal or contacting its service."""

import ast
import json
import shlex
import shutil
import subprocess
import tempfile
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest

from tests.test_audit import complete_shard, group_manifest


@pytest.fixture
def helpers():
    path = Path(__file__).resolve().parents[1] / "modal_app.py"
    tree = ast.parse(path.read_text())
    names = {"_merge", "_download_group", "_latest_sweep_group", "_commit", "_sweep_methods", "shard_plan", "sweep_manifest",
             "peer_partial", "bench_remote", "smoke_remote"}
    selected = []
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in names:
            node.decorator_list = []
            selected.append(node)
        elif isinstance(node, ast.Assign) and any(isinstance(target, ast.Name) and target.id in ("FAMILIES", "PEER_GRID", "PEER_MODULES")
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


def test_default_pull_skips_newer_targeted_results_and_invalid_manifests(helpers):
    manifests = {
        "20261205_sweep": dict(manifest_version=1, group="20261205_sweep", planned_shards=["kv-honest"],
                              shard_states={"kv-honest": ["kv"]}),
        "20261206_wrong-group": dict(manifest_version=1, group="other", planned_shards=["kv-honest"],
                                    shard_states={"kv-honest": ["kv"]}),
        "20261207_peer": dict(experiment="peer-partial"),
    }
    groups = [*manifests, "20261208_targeted"]

    def listdir(path):
        if path == "/":
            return [SimpleNamespace(path=group, type="directory") for group in groups]
        group = path.strip("/")
        names = ["run.json"] + (["manifest.json"] if group in manifests else [])
        return [SimpleNamespace(path=f"/{group}/{name}") for name in names]

    helpers["modal"] = SimpleNamespace(volume=SimpleNamespace(FileEntryType=SimpleNamespace(DIRECTORY="directory")))
    helpers["results_vol"] = SimpleNamespace(
        listdir=listdir,
        read_file=lambda path: [json.dumps(manifests[Path(path).parent.name]).encode()],
    )
    assert helpers["_latest_sweep_group"]() == "20261205_sweep"
    del manifests["20261205_sweep"]
    with pytest.raises(ValueError, match="use --group"):
        helpers["_latest_sweep_group"]()


@pytest.mark.skipif(shutil.which("git") is None, reason="git is not installed (the Modal image has no git)")
@pytest.mark.parametrize("changed", ["modal_app.py", "experiments/example.py", "tests/test_example.py"])
def test_source_provenance_detects_changes_outside_neumann(helpers, tmp_path, monkeypatch, changed):
    def git(*args):
        return subprocess.run(["git", *args], cwd=tmp_path, check=True, capture_output=True, text=True)

    git("init", "-q")
    (tmp_path / "tracked").write_text("initial")
    git("add", "tracked")
    git("-c", "user.name=Test", "-c", "user.email=test@example.invalid", "commit", "-qm", "initial")
    monkeypatch.chdir(tmp_path)
    helpers["subprocess"] = subprocess
    commit = helpers["_commit"]()
    assert commit == git("rev-parse", "HEAD").stdout.strip()
    path = tmp_path / changed
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("new uploaded source")
    assert helpers["_commit"]() == commit + "-dirty"


@pytest.mark.parametrize("module,experiment", [("neumann.peer_partial", "peer-partial"),
                                               ("neumann.peer_remask", "peer-remask")])
def test_peer_experiment_dispatch_is_separate_and_allowlisted(helpers, tmp_path, monkeypatch, module, experiment):
    calls = []

    class Remote:
        def with_options(self, **options):
            self.options = options
            return self

        def spawn(self, *args):
            calls.append((self.options, args))
            return SimpleNamespace(get=lambda: {})

    helpers["peer_partial_remote"] = Remote()
    helpers["_commit"] = lambda: "source"
    helpers["time"] = SimpleNamespace(strftime=lambda *args: "stamp")
    monkeypatch.chdir(tmp_path)
    helpers["peer_partial"](gpus="H100!:2", states="kv", regimes="latency", module=module,
                            args="--profile h100 --cases remask --rounds 1", shares="0,0.5")
    assert (tmp_path / "results" / experiment / f"stamp_{experiment}").is_dir()
    assert len(calls) == 1
    options, arguments = calls[0]
    assert options == {"gpu": "H100!:2"}
    assert arguments[-1] == module
    assert arguments[2] == f"stamp_{experiment}"
    assert "--cases remask --rounds 1" in arguments[0]
    assert "--chains warps" in arguments[0]
    with pytest.raises(ValueError, match="unsupported peer experiment"):
        helpers["peer_partial"](module="arbitrary.module")
    assert len(calls) == 1


def test_ungrouped_calls_do_not_return_previous_invocation_artifacts(helpers, tmp_path):
    calls = []

    def run(command, **kwargs):
        directory = Path(command[command.index("--out") + 1])
        calls.append(directory)
        (directory / f"run{len(calls)}.json").write_text("{}")
        if len(calls) == 1:
            (directory / "latest.json").write_text("first full run")

    helpers["subprocess"] = SimpleNamespace(run=run)
    helpers["threading"] = threading
    helpers["cache"] = SimpleNamespace(commit=lambda: None)
    helpers["tempfile"] = SimpleNamespace(mkdtemp=lambda prefix: tempfile.mkdtemp(prefix=prefix, dir=tmp_path))
    first = helpers["bench_remote"]("--profile t4", "source")
    second = helpers["bench_remote"]("--profile t4 --states kv", "source")
    assert "latest.json" in first
    assert set(second) == {"run2.json"}
    assert calls[0] != calls[1]


def test_failed_smoke_exposes_pytest_diagnostics_in_logs_and_exception(helpers, capsys):
    failure = "FAILED tests/test_gpu.py::test_reader - AssertionError: wrong answer\n"
    stderr = "CUDA compiler diagnostic\n"

    def run(command, **kwargs):
        if command[0] == "nvidia-smi":
            return SimpleNamespace(returncode=0)
        assert kwargs["env"]["NEUMANN_REQUIRE_GPU"] == "1"
        if kwargs.get("check"):
            raise subprocess.CalledProcessError(1, command, output=failure, stderr=stderr)
        return SimpleNamespace(returncode=1, stdout=failure, stderr=stderr)

    helpers["subprocess"] = SimpleNamespace(run=run)
    helpers["os"] = SimpleNamespace(environ={})
    with pytest.raises(RuntimeError, match="test_reader") as caught:
        helpers["smoke_remote"]()
    assert failure in str(caught.value)
    assert stderr in str(caught.value)
    log = capsys.readouterr().out
    assert failure in log and stderr in log
