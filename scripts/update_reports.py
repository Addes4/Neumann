"""Regenerate documentation from audited saved runs without rewriting results."""

import argparse
import json
import os
from pathlib import Path
import re
import sys
import tempfile

# Support running this file directly from the repository root.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from neumann import report


REQUIRED_PLOTS = (
    ("time_vs_length", "Response time versus challenge length"),
    ("freed_vs_time", "Memory freed versus extra response time"),
)


def load_source(path):
    """Resolve mutable latest to an identical immutable saved run."""
    result = json.loads(path.read_text())
    run_id = result["run_id"]
    if not isinstance(run_id, str) or Path(run_id).name != run_id:
        raise ValueError(f"{path}: invalid run_id")
    immutable = path.parent / f"{run_id}.json"
    if not immutable.is_file():
        raise ValueError(f"immutable source is missing: {immutable}")
    if path.name != immutable.name and path.name != "latest.json":
        raise ValueError(f"{path}: expected latest.json or {immutable.name}")
    if json.loads(immutable.read_text()) != result:
        raise ValueError(f"{path}: does not match immutable source {immutable}")
    return result, immutable


def validate(result, hardware, source):
    """Fail closed on incomplete, mixed-hardware, or incompatible runs."""
    prefix = f"{source}: "
    if result.get("quick"):
        raise ValueError(prefix + "quick runs cannot populate reports")
    if result.get("experimental"):
        raise ValueError(prefix + "experimental runs cannot populate reports")
    if result.get("errors") or result.get("run_status") != "completed":
        raise ValueError(prefix + "run has errors or is not completed")
    audit = result.get("group_audit") or {}
    if audit.get("ok") is not True or audit.get("manifest_known") is not True:
        raise ValueError(prefix + "complete group audit is required")
    for field in ("errors", "missing_shards", "unexpected_shards", "missing_states"):
        if audit.get(field):
            raise ValueError(prefix + f"group audit has {field}")
    if any(shard.get("ok") is not True for shard in audit.get("shards", [])):
        raise ValueError(prefix + "group audit has failed shards")
    sharded = result.get("sharded") or {}
    for field in ("complete", "analysis_compatible", "same_gpu_model", "same_commit"):
        if sharded.get(field) is not True:
            raise ValueError(prefix + f"sharded.{field} must be true")
    identities = sharded.get("consistency", {}).get("states", {})
    if not identities or any(state.get("identity") != "matching" for state in identities.values()):
        raise ValueError(prefix + "matching source-state identities are required")
    analysis = result.get("analysis") or {}
    if analysis.get("blocked") or analysis.get("status") == "blocked":
        raise ValueError(prefix + "analysis is blocked")
    if analysis.get("analysis_compatible") is False:
        raise ValueError(prefix + "analysis is incompatible")
    env = result["env"]
    gpu = env.get("gpu", "")
    if not re.search(rf"\b{hardware}\b", gpu, re.IGNORECASE):
        raise ValueError(prefix + f"expected {hardware} GPU, got {gpu!r}")
    models = [record.get("gpu") for record in result["records"]]
    models.extend(shard.get("gpu") for shard in env.get("shards", []))
    if not models or any(model != gpu for model in models):
        raise ValueError(prefix + "records and shards must use the same GPU model")
    if any(record.get("y_matches_honest") is False for record in result["records"]):
        raise ValueError(prefix + "incorrect records cannot populate reports")
    if any(shard.get("quick") or shard.get("experimental") for shard in env.get("shards", [])):
        raise ValueError(prefix + "quick or experimental shards cannot populate reports")


def plot_paths(result, source):
    return [
        (source.parent / f"{result['run_id']}_{suffix}.png", label)
        for suffix, label in REQUIRED_PLOTS
    ]


def verify_plots(result, source):
    for path, _ in plot_paths(result, source):
        if not path.is_file():
            raise ValueError(f"required plot missing: {path}; use --plots to generate from saved data")


def relative_link(path, document):
    return Path(os.path.relpath(path.resolve(), document.parent.resolve())).as_posix()


def render_readme(result, source, readme):
    # fill_readme writes a Path, so stage its output away from the actual docs.
    with tempfile.TemporaryDirectory(prefix=".neumann-reports-", dir=readme.parent) as directory:
        staged = Path(directory) / "README.md"
        staged.write_text(readme.read_text())
        report.fill_readme(result, staged)
        text = staged.read_text()
    assets = [source] + [path for path, _ in plot_paths(result, source)]
    for asset in assets:
        old_link = f"results/{asset.name}"
        text = text.replace(f"]({old_link})", f"]({relative_link(asset, readme)})")
        text = text.replace(f"`{old_link}`", f"`{relative_link(asset, readme)}`")
    return text


def render_h100(result, source, destination):
    source_link = relative_link(source, destination)
    parts = [
        "# H100 saved-run report",
        f"Source: [`{source_link}`]({source_link}).",
        "This uses the larger H100 profile. The host and GPU differ from the T4 run; "
        "this is not a controlled speedup comparison.",
        "Full-cheat windows do not exclude smaller partial cheats. Logical-memory, free-eviction and "
        "unpriced-host assumptions apply; these are not production deadlines.",
        report.headline(result),
    ]
    images = plot_paths(result, source)
    mask = source.parent / f"{result['run_id']}_mask.png"
    if mask.is_file():
        images.append((mask, "Masked-state throughput and response time"))
    for path, label in images:
        parts.append(f"![{label}]({relative_link(path, destination)})")
    parts.extend([
        "<details>\n<summary>Generated audit tables</summary>\n",
        report.markdown(result),
        "</details>",
    ])
    return "\n\n".join(parts) + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--t4", type=Path, default=Path("results/latest.json"))
    parser.add_argument("--h100", type=Path, required=True)
    parser.add_argument("--readme", type=Path, default=Path("README.md"))
    parser.add_argument("--h100-report", type=Path, default=Path("docs/H100.md"))
    parser.add_argument("--plots", action="store_true", help="regenerate plots from saved results")
    args = parser.parse_args(argv)
    try:
        destinations = [args.readme.resolve(), args.h100_report.resolve()]
        if len(set(destinations)) != 2 or any(path.suffix.lower() != ".md" for path in destinations):
            raise ValueError("outputs must be distinct Markdown files")
        t4, t4_source = load_source(args.t4)
        h100, h100_source = load_source(args.h100)
        sources = [(t4, "T4", t4_source), (h100, "H100", h100_source)]
        for result, hardware, source in sources:
            validate(result, hardware, source)
            report.annotate(result)
            validate(result, hardware, source)
        for result, _, source in sources:
            if args.plots:
                report.plots(result, source.parent)
            verify_plots(result, source)
        readme_text = render_readme(t4, t4_source, args.readme)
        h100_text = render_h100(h100, h100_source, args.h100_report)
        # Finish validation and rendering for both sources before touching either document.
        if not args.h100_report.parent.is_dir():
            raise ValueError(f"report directory does not exist: {args.h100_report.parent}")
        args.readme.write_text(readme_text)
        args.h100_report.write_text(h100_text)
    except (OSError, ValueError, KeyError, TypeError, AssertionError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
