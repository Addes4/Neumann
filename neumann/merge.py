"""Merge shard results (one run split over several GPUs) into one results file, then re-run the analysis and plots.

    python -m neumann.merge results/shards/<group>/*.json --out results [--no-latest]

Every record keeps the name of its shard and the GPU UUID it ran on. Cheater-vs-honest differences are paired on the
same GPU inside each shard (extra_ms_paired), so they don't depend on which physical GPU a shard got. The window
edges (honest p99 vs cheater p5) compare records from different GPUs of the same model; the merged JSON says so.
"""

import argparse
import datetime as dt
import json
import shutil
from pathlib import Path

from . import report
from .audit import audit_group


def check_consistency(res, field, sources, state_kind=None):
    """Keep conflicting source values visible without dropping their records."""
    matches = all(source["value"] == sources[0]["value"] for source in sources)
    if not matches:
        detail = ", ".join(f"{source['shard']}={source['value']!r}" for source in sources)
        error = dict(what="merge", field=field, sources=sources,
                     error=f"incompatible {field}: {detail}")
        if state_kind is not None:
            error["state_kind"] = state_kind
            error["error"] = f"state {state_kind}: {error['error']}"
        res["errors"].append(error)
    return matches


def validate_provenance(res, shards):
    consistency = {}
    for field in ("schema_version", "profile", "quick", "item_bytes"):
        sources = []
        for shard in shards:
            if field == "item_bytes":
                value = shard["config"].get(field)
            elif field == "quick":
                value = shard.get(field, False)
            else:
                value = shard.get(field)
            sources.append(dict(shard=shard.get("shard") or shard["run_id"], value=value))
        consistency[field] = check_consistency(res, field, sources)
    masked_sources = [
        dict(shard=shard.get("shard") or shard["run_id"], value=shard["config"].get("mask_seed"))
        for shard in shards if any(record.get("mask_rounds") for record in shard["records"])
    ]
    consistency["mask_seed"] = check_consistency(res, "mask_seed", masked_sources) if masked_sources else True

    states = {}
    for shard in shards:
        name = shard.get("shard") or shard["run_id"]
        for state in shard.get("states", []):
            states.setdefault(state["kind"], []).append(dict(shard=name, state=state))

    consistency["states"] = {}
    for kind, sources in states.items():
        state_consistency = {}
        for field in ("bytes", "model", "dtype"):
            values = [dict(shard=source["shard"], value=source["state"].get(field)) for source in sources]
            state_consistency[field] = check_consistency(res, field, values, state_kind=kind)
        hashes = [dict(shard=source["shard"], value=source["state"]["sha256"])
                  for source in sources if source["state"].get("sha256")]
        missing = [source["shard"] for source in sources if not source["state"].get("sha256")]
        hash_status = "unknown"
        if len(hashes) >= 2:
            if check_consistency(res, "sha256", hashes, state_kind=kind):
                hash_status = "matching"
            else:
                hash_status = "mismatched"
        identity = hash_status
        if missing and hash_status != "mismatched":
            identity = "unknown"
        state_consistency.update(sha256=hash_status, identity=identity,
                                 shards_with_hash=[source["shard"] for source in hashes],
                                 shards_without_hash=missing)
        consistency["states"][kind] = state_consistency
    res["sharded"]["consistency"] = consistency
    res["sharded"]["analysis_compatible"] = not any(error["what"] == "merge" for error in res["errors"])


def merge(paths: list[Path], replace_shards: bool = False, manifest=None) -> dict:
    paths = [path for path in paths if Path(path).name not in ("manifest.json", "group_audit.json")]
    shards = [json.loads(Path(p).read_text()) for p in paths]
    shards = [s for s in shards if s.get("records") is not None]
    if not shards:
        raise SystemExit("no shard results to merge")
    selected = {}
    for shard in shards:
        name = shard.get("shard") or shard["run_id"]
        if name in selected and not replace_shards:
            raise ValueError(f"duplicate shard {name}; use --replace-shards with replacement files last")
        selected[name] = shard
    shards = list(selected.values())
    first = shards[0]
    created = dt.datetime.now(dt.timezone.utc)
    env = dict(first["env"])
    env["shards"] = [dict(shard=s.get("shard") or s["run_id"], run_id=s["run_id"], gpu=s["env"].get("gpu"),
                           gpu_uuid=s["env"].get("gpu_uuid"), nvidia_smi=s["env"].get("nvidia_smi"),
                           git_commit=s["env"].get("git_commit"), phases=s.get("phases"),
                           methods=s["config"].get("methods"), run_status=s.get("run_status", "unknown"),
                           config=s["config"], schema_version=s["schema_version"], profile=s["profile"],
                           quick=s.get("quick", False), states=s.get("states", []))
                     for s in shards]
    commits = {s["env"].get("git_commit") for s in shards}
    gpus = {s["env"].get("gpu") for s in shards}
    gpu_slug = str(env.get("gpu", "gpu")).split("(")[0].strip().replace(" ", "-").replace("NVIDIA-", "")
    res = dict(schema_version=first["schema_version"], profile=first["profile"], quick=first.get("quick", False),
                run_id=f"{created:%Y%m%dT%H%M%S%fZ}_{gpu_slug}_{first['profile']}{'_quick' if first.get('quick') else ''}"
                      f"_sharded{len(shards)}",
               created_utc=created.isoformat(), env=env,
               config=dict(first["config"], methods=sorted({m for s in shards for m in s["config"].get("methods", [])})),
               sharded=dict(n=len(shards), same_gpu_model=len(gpus) == 1, same_commit=len(commits) == 1,
                            note="Records come from separate containers (one GPU each, same GPU model). Cheater vs "
                                 "honest differences are paired on the same GPU and nonce inside each shard; window "
                                 "edges compare honest and cheater records that may come from different physical GPUs."),
                states=[], compression=[], correctness=[], records=[], skipped=[], errors=[])
    for key in ("methods", "lengths", "mask_rounds", "fractions", "comp_offload_fractions"):
        res["config"][key] = sorted({value for shard in shards for value in shard["config"].get(key, [])})
    res["phases"] = sorted({phase for shard in shards for phase in shard.get("phases", [])})
    res["source_files"] = [str(path) for path in paths]
    statuses = {shard.get("run_status", "unknown") for shard in shards}
    res["run_status"] = "completed" if statuses == {"completed"} else "incomplete_or_legacy"
    seen_states, seen_comp = set(), set()
    for s in shards:
        name = s.get("shard") or s["run_id"]
        uuid = s["env"].get("gpu_uuid")
        for st in s.get("states", []):
            if st["kind"] not in seen_states:
                seen_states.add(st["kind"])
                res["states"].append(st)
        for c in s.get("compression", []):
            k = (c.get("state_kind"), c.get("codec"), c.get("mask_rounds"), c.get("on_sample"))
            if k not in seen_comp:
                seen_comp.add(k)
                res["compression"].append(c)
        for key in ("correctness", "records", "skipped", "errors"):
            for r in s.get(key, []):
                res[key].append(dict(r, shard=name, gpu_uuid=uuid))
    if len(gpus) > 1:
        res["errors"].append(dict(what="merge", error=f"shards ran on different GPU models: {sorted(map(str, gpus))}"))
    validate_provenance(res, shards)
    if res["errors"] and res["run_status"] == "completed":
        res["run_status"] = "completed_with_errors"
    res["execution_status"] = res["run_status"]
    res["group_audit"] = audit_group(shards, manifest)
    res["sweep_manifest"] = manifest
    res["sharded"]["complete"] = res["group_audit"]["ok"]
    if not res["group_audit"]["ok"]:
        res["run_status"] = "incomplete" if manifest else "incomplete_or_legacy"
    res["publication_eligible"] = (res["group_audit"]["ok"] and res["group_audit"]["latest_eligible"]
                                   and res["sharded"]["analysis_compatible"] and not res["errors"])
    return report.annotate(res)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("paths", nargs="+")
    ap.add_argument("--out", default="results")
    ap.add_argument("--no-latest", action="store_true", help="don't overwrite <out>/latest.json")
    ap.add_argument("--replace-shards", action="store_true",
                    help="replace a named shard with the last file for it (pass repair files last)")
    ap.add_argument("--manifest", type=Path, help="validate whole-sweep completeness against launch intent")
    a = ap.parse_args(argv)
    paths = [Path(path) for path in a.paths]
    manifest_path = a.manifest
    if manifest_path is None:
        manifests = [path for path in paths if path.name == "manifest.json"]
        if len(manifests) == 1:
            manifest_path = manifests[0]
    manifest = json.loads(manifest_path.read_text()) if manifest_path else None
    res = merge(paths, replace_shards=a.replace_shards, manifest=manifest)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    p = out / f"{res['run_id']}.json"
    temporary = p.with_suffix(".tmp")
    temporary.write_text(json.dumps(res, indent=1))
    temporary.replace(p)
    print("wrote", p)
    if not a.no_latest and res["publication_eligible"]:
        latest_temporary = out / f"{res['run_id']}_latest.tmp"
        shutil.copy(p, latest_temporary)
        latest_temporary.replace(out / "latest.json")
        print("wrote", out / "latest.json")
    elif not a.no_latest:
        print("latest unchanged: sweep is incomplete, incompatible, or not eligible for publication")
    for f in report.plots(res, out):
        print("plot", f)
    print(report.summary(res))
    if res["errors"]:
        print(f"{len(res['errors'])} error(s):", *[f"  {e.get('shard', '')} {e['what']}: {e['error'][:150]}"
                                                    for e in res["errors"]], sep="\n")


if __name__ == "__main__":
    main()
