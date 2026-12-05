"""Documentation generation uses saved results and fails before updating either doc."""

import copy
import json
from pathlib import Path

import pytest

from scripts import update_reports


def saved_result(hardware):
    gpu = "Tesla T4"
    if hardware == "h100":
        gpu = "NVIDIA H100 80GB HBM3"
    return {
        "run_id": f"saved_{hardware}",
        "run_status": "completed",
        "quick": False,
        "env": {"gpu": gpu},
        "group_audit": {"ok": True, "manifest_known": True},
        "sharded": {
            "complete": True,
            "analysis_compatible": True,
            "same_gpu_model": True,
            "same_commit": True,
            "consistency": {"states": {"weights": {"identity": "matching"}}},
        },
        "records": [{"gpu": gpu, "method": "honest"}],
        "errors": [],
    }


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    results = tmp_path / "results"
    results.mkdir()
    (tmp_path / "docs").mkdir()
    for hardware in ("t4", "h100"):
        result = saved_result(hardware)
        source = results / f"{result['run_id']}.json"
        source.write_text(json.dumps(result))
        for path, _ in update_reports.plot_paths(result, source):
            path.write_bytes(b"test plot")
    (results / "latest.json").write_bytes((results / "saved_t4.json").read_bytes())
    readme = tmp_path / "README.md"
    readme.write_text(
        "# Existing introduction\n"
        "<!-- RESULTS:HEADLINE -->\n<!-- /RESULTS:HEADLINE -->\n"
        "<!-- RESULTS:PLOTS -->\n<!-- /RESULTS:PLOTS -->\n"
        "<!-- RESULTS:TABLES -->\n<!-- /RESULTS:TABLES -->\n"
    )
    (tmp_path / "docs/H100.md").write_text("Old H100 report\n")
    monkeypatch.setattr(update_reports.report, "annotate", lambda result: result)
    monkeypatch.setattr(update_reports.report, "headline", lambda result: f"Headline {result['run_id']}")
    monkeypatch.setattr(update_reports.report, "markdown", lambda result: f"Tables {result['run_id']}")
    return tmp_path


def arguments():
    return ["--t4", "results/saved_t4.json", "--h100", "results/saved_h100.json"]


def snapshot(root):
    return {path: path.read_bytes() for path in root.rglob("*") if path.is_file()}


@pytest.mark.parametrize("hardware", ["t4", "h100"])
@pytest.mark.parametrize("problem", [
    "hardware", "record_hardware", "shard_hardware", "quick", "experimental",
    "incomplete", "audit", "missing_audit", "blocked", "incompatible",
    "error", "status", "wrong_answer", "unknown_identity", "missing_identity",
])
def test_reject_before_changing_either_doc(workspace, hardware, problem):
    source = workspace / "results" / f"saved_{hardware}.json"
    result = json.loads(source.read_text())
    if problem == "hardware":
        result["env"]["gpu"] = "NVIDIA A100"
    elif problem == "record_hardware":
        result["records"][0]["gpu"] = "NVIDIA A100"
    elif problem == "shard_hardware":
        result["env"]["shards"] = [{"gpu": "NVIDIA A100"}]
    elif problem in ("quick", "experimental"):
        result[problem] = True
    elif problem == "incomplete":
        result["sharded"]["complete"] = False
    elif problem == "audit":
        result["group_audit"]["ok"] = False
    elif problem == "missing_audit":
        del result["group_audit"]
    elif problem == "blocked":
        result["analysis"] = {"blocked": True}
    elif problem == "incompatible":
        result["sharded"]["analysis_compatible"] = False
    elif problem == "error":
        result["errors"] = [{"error": "failure"}]
    elif problem == "status":
        result["run_status"] = "running"
    elif problem == "wrong_answer":
        result["records"][0]["y_matches_honest"] = False
    elif problem == "unknown_identity":
        result["sharded"]["consistency"]["states"]["weights"]["identity"] = "unknown"
    elif problem == "missing_identity":
        del result["sharded"]["consistency"]
    source.write_text(json.dumps(result))
    before = snapshot(workspace)
    with pytest.raises(SystemExit):
        update_reports.main(arguments())
    assert snapshot(workspace) == before


def test_latest_uses_immutable_citations_and_never_writes_results(workspace, monkeypatch):
    before = snapshot(workspace / "results")
    original_write = Path.write_text

    def guard_write(path, *args, **kwargs):
        assert path.suffix != ".json", "result JSON must never be written"
        return original_write(path, *args, **kwargs)

    monkeypatch.setattr(Path, "write_text", guard_write)
    update_reports.main(["--h100", "results/saved_h100.json"])
    readme = (workspace / "README.md").read_text()
    assert "results/saved_t4.json" in readme
    assert "latest.json" not in readme
    assert "# Existing introduction" in readme
    assert snapshot(workspace / "results") == before
    first = snapshot(workspace)
    update_reports.main(["--h100", "results/saved_h100.json"])
    assert snapshot(workspace) == first


@pytest.mark.parametrize("problem", ["missing", "mismatched"])
def test_latest_requires_matching_immutable_source(workspace, problem):
    source = workspace / "results/saved_t4.json"
    if problem == "missing":
        source.unlink()
    else:
        result = json.loads(source.read_text())
        result["quick"] = True
        source.write_text(json.dumps(result))
    before = snapshot(workspace)
    with pytest.raises(SystemExit):
        update_reports.main(["--h100", "results/saved_h100.json"])
    assert snapshot(workspace) == before


def test_h100_links_and_report_functions(workspace):
    (workspace / "results/saved_h100_mask.png").write_bytes(b"optional mask")
    update_reports.main(arguments())
    text = (workspace / "docs/H100.md").read_text()
    assert "[`../results/saved_h100.json`](../results/saved_h100.json)" in text
    for suffix in ("time_vs_length", "freed_vs_time", "mask"):
        assert f"](../results/saved_h100_{suffix}.png)" in text
    assert "Headline saved_h100" in text
    assert "Tables saved_h100" in text
    assert "larger H100 profile" in text
    assert "not a controlled speedup" in text


def test_missing_plots_rejected_before_docs_change(workspace):
    (workspace / "results/saved_h100_freed_vs_time.png").unlink()
    before = snapshot(workspace)
    with pytest.raises(SystemExit):
        update_reports.main(arguments())
    assert snapshot(workspace) == before


def test_explicit_plot_generation_uses_only_loaded_data(workspace, monkeypatch):
    (workspace / "results/saved_h100_freed_vs_time.png").unlink()
    calls = []

    def generate(result, directory):
        calls.append(copy.deepcopy(result))
        for path, _ in update_reports.plot_paths(result, directory / f"{result['run_id']}.json"):
            path.write_bytes(b"generated by mocked renderer")

    monkeypatch.setattr(update_reports.report, "plots", generate)
    before = {path: path.read_bytes() for path in (workspace / "results").glob("*.json")}
    update_reports.main(arguments() + ["--plots"])
    assert [result["run_id"] for result in calls] == ["saved_t4", "saved_h100"]
    assert all(path.read_bytes() == content for path, content in before.items())


def test_reannotated_blocked_analysis_rejected_before_docs(workspace, monkeypatch):
    def annotate(result):
        result["analysis"] = {"blocked": True}
        return result

    monkeypatch.setattr(update_reports.report, "annotate", annotate)
    before = snapshot(workspace)
    with pytest.raises(SystemExit):
        update_reports.main(arguments())
    assert snapshot(workspace) == before


def test_render_failure_does_not_update_either_doc(workspace, monkeypatch):
    def broken_markdown(result):
        if result["run_id"] == "saved_h100":
            raise ValueError("render failed")
        return "T4 tables"

    monkeypatch.setattr(update_reports.report, "markdown", broken_markdown)
    before = snapshot(workspace)
    with pytest.raises(SystemExit):
        update_reports.main(arguments())
    assert snapshot(workspace) == before
