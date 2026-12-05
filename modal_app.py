"""Run the benchmark on Modal GPUs.

Pick the smallest command that answers your question:

    modal run modal_app.py::smoke                       # ~2 min   GPU kernel tests on a T4
    modal run modal_app.py::quick                       # ~3-4 min --quick bench (small state, few points) on one T4
    modal run modal_app.py::quick --args "--states kv --phases sweep --methods honest,compress_perread"
    modal run --detach modal_app.py::sweep              # full t4 profile, split over ~13 T4s running in parallel
    modal run modal_app.py::pull                        # fetch + merge the latest sweep (works mid-run too)
    modal run --detach modal_app.py::sweep --gpu H100 --profile h100 --memory 196608 --cpu 16
    modal run modal_app.py::main --gpu T4 --args "--profile t4"   # old way: everything serially on one GPU

Every shard writes its JSON to the `neumann-results` volume as it goes (committed every 30 s), so a lost
connection loses nothing: `pull` merges whatever is there. Merged results land in results/ (and results/latest.json,
which the front end reads). Quick runs land in results/quick/ and never touch results/latest.json.
Model downloads and built state are cached in the `neumann-cache` volume.
"""

import json
import os
import shlex
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

import modal

app = modal.App("neumann")

base = (
    modal.Image.from_registry("nvidia/cuda:12.8.1-devel-ubuntu24.04", add_python="3.12")
    .pip_install("numpy", "cupy-cuda12x", "pytest", "zstandard", "lz4", "matplotlib", "pyarrow")
)
full = base.pip_install("torch", index_url="https://download.pytorch.org/whl/cu128").pip_install(
    "transformers", "accelerate", "huggingface_hub"
)
IGNORE = [".venv", ".git", "results", "logs", "**/__pycache__", ".pytest_cache", "docs", "*.ipynb", ".claude"]
smoke_image = base.add_local_dir(".", "/repo", ignore=IGNORE)
full_image = full.add_local_dir(".", "/repo", ignore=IGNORE)
cache = modal.Volume.from_name("neumann-cache", create_if_missing=True)
results_vol = modal.Volume.from_name("neumann-results", create_if_missing=True)
LOCAL_PY = ".venv/bin/python" if Path(".venv/bin/python").exists() else "python3"


@app.function(gpu="T4", image=smoke_image, timeout=900)
def smoke_remote() -> str:
    subprocess.run(["nvidia-smi"], check=False)
    r = subprocess.run(["python", "-m", "pytest", "-q", "-x", "tests/"], cwd="/repo", capture_output=True,
                       text=True, check=False, env={**os.environ, "NEUMANN_REQUIRE_GPU": "1"})
    output = r.stdout[-6000:] + r.stderr[-3000:]
    if r.returncode:
        print(r.stdout, flush=True)
        print(r.stderr, flush=True)
        raise RuntimeError(f"GPU smoke pytest failed (exit {r.returncode}):\n{output}")
    return output


@app.local_entrypoint()
def smoke():
    print(smoke_remote.remote())


@app.function(gpu="T4", image=full_image, timeout=3 * 3600, memory=65536, cpu=8,
              volumes={"/cache": cache, "/results": results_vol})
def bench_remote(args: str, commit: str = "", group: str = "", shard: str = "") -> dict:
    import os

    # Modal can reuse a container; an ungrouped call must not return an earlier call's latest.json.
    out = Path("/results") / group / (shard or "all") if group else Path(tempfile.mkdtemp(prefix="neumann-bench-"))
    out.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "HF_HOME": "/cache/hf", "NEUMANN_CACHE": "/cache/neumann",
           "NEUMANN_STATE_CACHE": "/cache/state", "PYTHONUNBUFFERED": "1", "NEUMANN_GIT_COMMIT": commit,
           # in a sweep only one shard per state writes the (GB-sized) state cache, so shards don't all upload it
           "NEUMANN_STATE_CACHE_WRITE": "1" if not group or shard.endswith("-honest") else "0"}
    stop = threading.Event()

    def committer():  # partial results become visible to `pull` while the shard runs
        while not stop.wait(30):
            try:
                results_vol.commit()
            except Exception as e:
                print("results commit failed:", repr(e), flush=True)

    t = threading.Thread(target=committer, daemon=True)
    if group:
        t.start()
    cmd = ["python", "-m", "neumann.bench", *shlex.split(args), "--out", str(out)]
    print(f"[{shard or 'bench'}]", " ".join(cmd), flush=True)
    try:
        subprocess.run(cmd, cwd="/repo", env=env, check=True)
    finally:
        stop.set()
        cache.commit()
        if group:
            results_vol.commit()
    keep = (lambda p: p.suffix == ".json" and p.name != "latest.json") if group else (lambda p: True)
    return {p.name: p.read_bytes() for p in out.glob("*") if p.is_file() and keep(p)}


def _commit() -> str:
    c = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    # Runner, experiment and test changes also change the uploaded program.
    dirty = subprocess.run(["git", "status", "--porcelain"], capture_output=True, text=True, check=True).stdout.strip()
    return c + ("-dirty" if dirty else "")


@app.function(image=smoke_image, timeout=120, volumes={"/results": results_vol})
def save_manifest_remote(group: str, manifest: dict):
    """Commit launch intent before any GPU shard can start."""
    directory = Path("/results") / group
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "manifest.json"
    if path.exists() and json.loads(path.read_text()) != manifest:
        raise ValueError(f"group {group} already has a different manifest")
    path.write_text(json.dumps(manifest, indent=2) + "\n")
    results_vol.commit()


def _merge(paths, out: Path, latest: bool, manifest_path: Path | None = None):
    from neumann.audit import audit_group

    manifest = json.loads(manifest_path.read_text()) if manifest_path else None
    audit = audit_group([json.loads(path.read_text()) for path in paths], manifest)
    audit_path = manifest_path.parent / "group_audit.json" if manifest_path else paths[0].parent / "group_audit.json"
    audit_path.write_text(json.dumps(audit, indent=2) + "\n")
    latest = latest and audit["ok"] and audit["latest_eligible"]
    if not audit["ok"]:
        print(f"group incomplete; preserving partial results without latest publication; audit: {audit_path}")
    cmd = [LOCAL_PY, "-m", "neumann.merge", *map(str, paths), "--out", str(out)] + ([] if latest else ["--no-latest"])
    if manifest_path:
        cmd += ["--manifest", str(manifest_path)]
    subprocess.run(cmd, check=True)


# One run, split by phase and method family. Every shard proves correctness first and pairs each cheater run with
# an honest run on the same GPU and nonce, so shards don't depend on each other.
FAMILIES = {
    "honest": "--phases calib,sweep --methods honest",
    "offload": "--phases sweep --methods offload_zerocopy,offload_naive,offload_swapin",
    "compress": "--phases sweep --methods compress_perread,compress_cooperative,compress_split,compress_bulk",
    "cpu": "--phases sweep --methods cpu_compute,hybrid_offload_zerocopy,hybrid_compress_perread,hybrid_compress_cooperative",
    "partial": "--phases partial",
    "mask-lo": "--phases mask --mask-rounds 1,4",
    "mask-hi": "--phases mask --mask-rounds 16,64",
}


def _sweep_methods() -> list[str]:
    """SWEEP_METHODS from neumann/bench.py, read as text (the local Modal client may not have numpy)."""
    import ast
    import re

    src = Path(__file__).with_name("neumann").joinpath("bench.py").read_text()
    return ast.literal_eval(re.search(r"^SWEEP_METHODS = (\[.*?\])", src, re.S | re.M).group(1))


def shard_plan(states: str, quick: bool, only: str = "") -> list[tuple[str, str]]:
    requested = states.split(",")
    if not requested or len(set(requested)) != len(requested) or any(state not in ("kv", "weights") for state in requested):
        raise ValueError("--states must be kv, weights, or kv,weights without duplicates")
    covered = {m for a in FAMILIES.values() if "--methods" in a for m in a.split("--methods ")[1].split()[0].split(",")}
    leftover = [m for m in _sweep_methods() if m not in covered]  # methods added later still get a shard
    families = dict(FAMILIES, **({"other": f"--phases sweep --methods {','.join(leftover)}"} if leftover else {}))
    plan = []
    for k in states.split(","):
        for fam, args in families.items():
            if quick and fam == "mask-hi":
                continue
            if quick and fam == "mask-lo":
                args = "--phases mask"  # the quick profile's own single mask round
            if fam == "honest" and k == "kv":
                args = args.replace("calib,sweep", "calib,sweep,recompute")
            plan.append((f"{k}-{fam}", f"--states {k} {args}"))
    if only:
        want = set(only.split(","))
        known = {name for name, _ in plan} | {name.split("-", 1)[1] for name, _ in plan}
        if want - known:
            raise ValueError(f"unknown --only shards or families: {', '.join(sorted(want - known))}")
        plan = [p for p in plan if p[0] in want or p[0].split("-", 1)[1] in want]
    return plan


def sweep_manifest(group, plan, states, commit, gpu, profile, quick, only="", no_latest=False, extra=""):
    """Save the exact plan, including restrictions that a later pull must not forget."""
    latest_eligible = (not quick and not only and not no_latest and gpu.upper() == "T4"
                       and profile == "t4" and set(states.split(",")) == {"kv", "weights"})
    return {
        "manifest_version": 1,
        "group": group,
        "requested_states": sorted({name.split("-", 1)[0] for name, _ in plan}),
        "state_filter": states.split(","),
        "planned_shards": [name for name, _ in plan],
        "shard_states": {name: shlex.split(args)[1].split(",") for name, args in plan},
        "source_commit": commit,
        "gpu": gpu,
        "profile": profile,
        "quick": quick,
        "only": only,
        "no_latest": no_latest,
        "latest_eligible": latest_eligible,
        "extra": extra,
    }


def _download_group(group, local):
    """Fetch the persisted plan and partial shard snapshots, without treating metadata as a shard."""
    manifest_path = None
    paths = []
    for entry in results_vol.listdir(f"/{group}", recursive=True):
        name = Path(entry.path).name
        if not name.endswith(".json") or name in ("latest.json", "group_audit.json"):
            continue
        path = local / name
        path.write_bytes(b"".join(results_vol.read_file(entry.path)))
        if name == "manifest.json":
            manifest_path = path
        else:
            paths.append(path)
    return sorted(set(paths)), manifest_path


def _latest_sweep_group():
    """Find launch intent, rather than assuming every results directory is a sweep."""
    groups = sorted((e.path.strip("/") for e in results_vol.listdir("/")
                     if e.type == modal.volume.FileEntryType.DIRECTORY), reverse=True)
    for group in groups:
        entries = results_vol.listdir(f"/{group}")
        manifest_entry = next((entry for entry in entries if Path(entry.path).name == "manifest.json"), None)
        if manifest_entry is None:
            continue
        try:
            manifest = json.loads(b"".join(results_vol.read_file(manifest_entry.path)))
        except (ValueError, UnicodeDecodeError):
            print(f"ignoring group {group}: invalid sweep manifest")
            continue
        if (isinstance(manifest, dict) and manifest.get("manifest_version") == 1
                and manifest.get("group") == group and manifest.get("planned_shards")
                and manifest.get("shard_states")):
            return group
    raise ValueError("no sweeps with a persisted manifest on the neumann-results volume; use --group for a legacy sweep")


@app.local_entrypoint()
def sweep(gpu: str = "T4", profile: str = "t4", states: str = "kv,weights", quick: bool = False, only: str = "",
          extra: str = "", memory: int = 65536, cpu: float = 8.0, tag: str = "", no_latest: bool = False):
    """Fan one run out over parallel GPUs, then merge. --only kv-offload,partial reruns just those shards."""
    group = f"{time.strftime('%Y%m%dT%H%M%S')}_{gpu}_{profile}{'_quick' if quick else ''}{('_' + tag) if tag else ''}"
    plan = shard_plan(states, quick, only)
    commit = _commit()
    flags = f"--profile {profile}{' --quick' if quick else ''} {extra}".strip()
    print(f"group {group}: {len(plan)} shards on {gpu}: {', '.join(n for n, _ in plan)}")
    print(f"if this terminal dies, results are still on the volume:  modal run modal_app.py::pull --group {group}")
    local = Path("results") / "shards" / group
    local.mkdir(parents=True, exist_ok=True)
    manifest = sweep_manifest(group, plan, states, commit, gpu, profile, quick, only, no_latest, extra)
    manifest_path = local / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    save_manifest_remote.remote(group, manifest)
    fn = bench_remote.with_options(gpu=gpu, memory=memory, cpu=cpu)
    calls = [(f"{flags} --shard {name} {args}", commit, group, name) for name, args in plan]
    t0, done = time.time(), 0
    for files in fn.starmap(calls, order_outputs=False, return_exceptions=True):
        done += 1
        if isinstance(files, BaseException):
            print(f"[{done}/{len(plan)}] shard failed: {files!r}")
            continue
        for name, data in files.items():
            (local / name).write_bytes(data)
        print(f"[{done}/{len(plan)}] {time.time() - t0:5.0f}s  {', '.join(files)}")
    # Failed calls can still have useful partial snapshots on the volume.
    paths, remote_manifest = _download_group(group, local)
    if not paths:
        from neumann.audit import audit_group

        audit = audit_group([], manifest)
        (local / "group_audit.json").write_text(json.dumps(audit, indent=2) + "\n")
        print(f"group incomplete: no shard snapshots; manifest and audit saved in {local}")
        return
    _merge(paths, Path("results") / ("quick" if quick else ""),
           latest=not quick and not no_latest, manifest_path=remote_manifest)


@app.local_entrypoint()
def pull(group: str = "", no_latest: bool = False):
    """Download a sweep's shard JSONs from the volume (finished or not) and merge them."""
    if not group:
        group = _latest_sweep_group()
    local = Path("results") / "shards" / group
    local.mkdir(parents=True, exist_ok=True)
    paths, manifest_path = _download_group(group, local)
    manifest = json.loads(manifest_path.read_text()) if manifest_path else None
    quick = manifest.get("quick", False) if manifest else "_quick" in group
    print(f"group {group}: {len(paths)} shard file(s) -> {local}")
    if paths:
        _merge(paths, Path("results") / ("quick" if quick else ""),
               latest=not quick and not no_latest, manifest_path=manifest_path)
    else:
        from neumann.audit import audit_group

        audit = audit_group([], manifest)
        (local / "group_audit.json").write_text(json.dumps(audit, indent=2) + "\n")
        print(f"group incomplete: no shard snapshots; audit saved in {local}")


@app.local_entrypoint()
def quick(gpu: str = "T4", profile: str = "t4", args: str = "--states kv"):
    """One container, --quick profile: for checking a change on a real GPU in a few minutes."""
    files = bench_remote.with_options(gpu=gpu).remote(f"--profile {profile} --quick {args}", _commit())
    out = Path("results") / "quick"
    out.mkdir(parents=True, exist_ok=True)
    for name, data in files.items():
        if name != "latest.json":
            (out / name).write_bytes(data)
            print("wrote", out / name)
    js = [out / n for n in files if n.endswith(".json") and n != "latest.json"]
    if js:
        subprocess.run([LOCAL_PY, "-c", "import json,sys; from neumann import report; "
                        "print(report.summary(json.load(open(sys.argv[1]))))", str(js[0])], check=False)


@app.local_entrypoint()
def main(gpu: str = "T4", args: str = "--profile t4", memory: int = 65536, cpu: float = 8.0):
    """Everything serially in one container (the original runner)."""
    fn = bench_remote.with_options(gpu=gpu, memory=memory, cpu=cpu)
    files = fn.remote(args, _commit())
    out = Path("results")
    out.mkdir(exist_ok=True)
    for name, data in files.items():
        (out / name).write_bytes(data)
        print("wrote", out / name)


# === crypto-mask ===
@app.function(image=smoke_image, gpu="T4", timeout=300, retries=0)
def crypto_mask_remote(size_mib: int) -> dict:
    """Only the generator and streaming kernels; no model or challenge sweep."""
    output = subprocess.check_output(["python", "-m", "experiments.crypto_mask", str(size_mib)],
                                     cwd="/repo", text=True)
    return json.loads(output)


@app.local_entrypoint()
def crypto_mask(gpu: str = "T4", profile: str = "t4", memory: int = 65536, cpu: float = 8.0,
                quick: bool = False):
    """Use the full KV profile's byte count for a data-independent throughput comparison."""
    size_mib = {"h100": 4032, "t4": 1008}[profile]
    if quick:
        size_mib = 64
    commit = _commit()
    result = crypto_mask_remote.with_options(gpu=gpu, memory=memory, cpu=cpu).remote(size_mib)
    result.update(git_commit=commit, profile=profile, quick=quick)
    output = Path("results/quick/crypto-mask" if quick else "results/crypto-mask")
    output.mkdir(exist_ok=True, parents=True)
    path = output / f"{profile}-{result['created_utc'].split('.')[0].replace(':', '')}.json"
    path.write_text(json.dumps(result, indent=2) + "\n")
    print("wrote", path)


# === masked-partial ===
@app.function(gpu="H100", image=full_image, timeout=900, memory=196608, cpu=16,
              volumes={"/cache": cache, "/results": results_vol})
def masked_partial_remote(args: str, commit: str, group: str, state_kind: str):
    directory = Path("/results") / group / state_kind
    directory.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "HF_HOME": "/cache/hf", "NEUMANN_CACHE": "/cache/neumann",
           "NEUMANN_STATE_CACHE": "/cache/state", "NEUMANN_STATE_CACHE_WRITE": "0",
           "PYTHONUNBUFFERED": "1", "NEUMANN_GIT_COMMIT": commit}
    command = ["python", "-m", "neumann.masked_partial", *shlex.split(args),
               "--states", state_kind, "--out", str(directory)]
    print(" ".join(command), flush=True)
    try:
        subprocess.run(command, cwd="/repo", env=env, check=True, timeout=840)
    finally:
        results_vol.commit()
    return {path.name: path.read_bytes() for path in directory.glob("*.json")}


@app.local_entrypoint()
def masked_partial(args: str = "", states: str = "kv,weights"):
    """Only targeted offload points, H100; results never update latest.json."""
    group = f"{time.strftime('%Y%m%dT%H%M%S')}_H100_masked-partial"
    print("group", group, flush=True)
    directory = Path("results") / "masked-partial" / group
    directory.mkdir(parents=True, exist_ok=True)
    calls = [(args, _commit(), group, state_kind) for state_kind in states.split(",")]
    for files in masked_partial_remote.starmap(calls, order_outputs=False):
        for name, data in files.items():
            (directory / name).write_bytes(data)
            print("wrote", directory / name, flush=True)


# === redteam ===
@app.function(gpu="H100", image=full_image, timeout=850, memory=196608, cpu=16,
              volumes={"/cache": cache, "/results": results_vol})
def redteam_remote(arguments: str, group: str, commit: str, test_all: bool = False):
    """Bounded isolated runner; never writes the benchmark's selected result."""
    output = Path("/results") / group / "redteam.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    env = {
        **os.environ, "HF_HOME": "/cache/hf", "NEUMANN_CACHE": "/cache/neumann",
        "NEUMANN_STATE_CACHE": "/cache/state", "NEUMANN_STATE_CACHE_WRITE": "0",
        "PYTHONUNBUFFERED": "1", "NEUMANN_GIT_COMMIT": commit,
    }
    try:
        validation_path = "tests/test_redteam.py"
        if test_all:
            validation_path = "tests/"
            env["NEUMANN_REQUIRE_GPU"] = "1"
        validation = subprocess.run(
            ["python", "-m", "pytest", "-q", validation_path],
            cwd="/repo", env=env, check=True, timeout=120, capture_output=True, text=True,
        )
        print(validation.stdout, flush=True)
        env["NEUMANN_REDTEAM_VALIDATION"] = validation.stdout
        (output.parent / "gpu_validation.txt").write_text(validation.stdout + validation.stderr)
        subprocess.run(
            ["python", "-m", "neumann.redteam", *shlex.split(arguments), "--out", str(output)],
            cwd="/repo", env=env, check=True, timeout=800,
        )
    finally:
        results_vol.commit()
    return output.read_bytes()


@app.local_entrypoint()
def redteam(gpu: str = "H100", arguments: str = "--profile h100 --quick", test_all: bool = False):
    from uuid import uuid4

    group = time.strftime("%Y%m%dT%H%M%S") + "_" + uuid4().hex[:8] + "_redteam"
    print("redteam group:", group, flush=True)
    payload = redteam_remote.with_options(gpu=gpu).remote(arguments, group, _commit(), test_all)
    output = Path("results") / (group + ".json")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_bytes(payload)
    print("wrote", output, flush=True)


# === masked-partial replicates ===
# Same grid on several separate GPUs (one container each), KV and weights on the same GPU, so the spread of the
# offload limit across machines can be measured instead of read off one container.
REPLICATE_BANDWIDTH_SHARES = "0,0.0025,0.005,0.0075,0.01,0.0125,0.015,0.0175,0.02,0.0225,0.025,0.0275,0.03,0.035,0.04"
REPLICATE_LATENCY_SHARES = "0,0.005,0.01,0.015,0.02,0.025,0.03,0.04,0.05,0.075,0.1"


@app.function(gpu="H100", image=full_image, timeout=3600, memory=196608, cpu=16,
              volumes={"/cache": cache, "/results": results_vol})
def masked_partial_replicate_remote(args: str, commit: str, group: str, replicate: str, regimes: str):
    directory = Path("/results") / group / replicate
    directory.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "HF_HOME": "/cache/hf", "NEUMANN_CACHE": "/cache/neumann",
           "NEUMANN_STATE_CACHE": "/cache/state", "NEUMANN_STATE_CACHE_WRITE": "0",
           "PYTHONUNBUFFERED": "1", "NEUMANN_GIT_COMMIT": commit}
    grids = dict(bandwidth=("fill", REPLICATE_BANDWIDTH_SHARES), latency=("warps", REPLICATE_LATENCY_SHARES))
    try:
        for regime_name in regimes.split(","):
            chains, shares = grids[regime_name]
            command = ["python", "-m", "neumann.masked_partial", "--states", "kv,weights", "--chains", chains,
                       "--shares", shares, "--shuffle-seed", f"{replicate}-{regime_name}",
                       *shlex.split(args), "--out", str(directory)]
            print(" ".join(command), flush=True)
            subprocess.run(command, cwd="/repo", env=env, check=True, timeout=3300)
            results_vol.commit()
    finally:
        results_vol.commit()
    # Containers that start in the same second write the same file name, so keep the replicate folder.
    return {f"{replicate}/{path.name}": path.read_bytes() for path in directory.glob("*.json")}


@app.local_entrypoint()
def masked_partial_replicates(args: str = "--mask-rounds 0,1 --layouts 4 --length 256 --runs 100 --honest-runs 200",
                              gpu: str = "H100", replicates: int = 8, regimes: str = "bandwidth,latency"):
    """The masked-partial grid on `replicates` separate GPUs; never updates latest.json."""
    group = f"{time.strftime('%Y%m%dT%H%M%S')}_{gpu}_masked-partial-replicates"
    print("group", group, flush=True)
    directory = Path("results") / "masked-partial-replicates" / group
    directory.mkdir(parents=True, exist_ok=True)
    fn = masked_partial_replicate_remote.with_options(gpu=gpu)
    calls = [(args, _commit(), group, f"r{index}", regimes) for index in range(replicates)]
    for files in fn.starmap(calls, order_outputs=False, return_exceptions=True):
        if isinstance(files, BaseException):
            print("replicate failed:", repr(files)[:300], flush=True)
            continue
        for name, data in files.items():
            (directory / name).parent.mkdir(parents=True, exist_ok=True)
            (directory / name).write_bytes(data)
            print("wrote", directory / name, flush=True)


# === peer-partial ===
# The "nearby capacity" attack: part of GPU 0's state sits in GPU 1's memory and is read over NVLink. One container
# per (GPU pair, state, regime); "H100!" pins H100 (a plain "H100" request can be served by an H200).
PEER_GRID = "0,0.005,0.01,0.02,0.03,0.04,0.05,0.075,0.1,0.125,0.15,0.175,0.2,0.25,0.3,0.5,1"
PEER_MODULES = {"neumann.peer_partial": "peer-partial", "neumann.peer_remask": "peer-remask"}


@app.function(gpu="H100!:2", image=full_image, timeout=2400, memory=196608, cpu=16,
              volumes={"/cache": cache, "/results": results_vol})
def peer_partial_remote(args: str, commit: str, group: str, label: str, module: str = "neumann.peer_partial"):
    if module not in PEER_MODULES:
        raise ValueError(f"unsupported peer experiment module: {module}")
    directory = Path("/results") / group / label
    directory.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "HF_HOME": "/cache/hf", "NEUMANN_CACHE": "/cache/neumann",
           "NEUMANN_STATE_CACHE": "/cache/state", "NEUMANN_STATE_CACHE_WRITE": "0",
           "PYTHONUNBUFFERED": "1", "NEUMANN_GIT_COMMIT": commit}
    stop = threading.Event()

    def committer():
        while not stop.wait(30):
            try:
                results_vol.commit()
            except Exception as error:
                print("results commit failed:", repr(error), flush=True)

    threading.Thread(target=committer, daemon=True).start()
    command = ["python", "-m", module, *shlex.split(args), "--out", str(directory)]
    print(" ".join(command), flush=True)
    try:
        subprocess.run(command, cwd="/repo", env=env, check=True, timeout=2300)
    finally:
        stop.set()
        results_vol.commit()
    return {f"{label}/{path.name}": path.read_bytes() for path in directory.glob("*.json")}


@app.local_entrypoint()
def peer_partial(gpus: str = "H100!:2", replicates: int = 1, states: str = "kv", regimes: str = "bandwidth,latency",
                 args: str = "--profile h100 --mask-rounds 1 --length 256 --runs 100 --honest-runs 200",
                 shares: str = PEER_GRID, tag: str = "", module: str = "neumann.peer_partial"):
    """Peer-GPU partial offload, one container per (GPU pair, replicate, state, regime); never updates latest.json."""
    if module not in PEER_MODULES:
        raise ValueError(f"unsupported peer experiment module: {module}")
    experiment = PEER_MODULES[module]
    group = f"{time.strftime('%Y%m%dT%H%M%S')}_{experiment}"
    print("group", group, flush=True)
    directory = Path("results") / experiment / group
    directory.mkdir(parents=True, exist_ok=True)
    chains = dict(bandwidth="fill", latency="warps")
    commit = _commit()
    calls = []
    for gpu in gpus.split(","):
        for replicate in range(replicates):
            for state in states.split(","):
                for regime_name in regimes.split(","):
                    label = f"{gpu.replace('!', '').replace(':', 'x')}_r{replicate}_{state}_{regime_name}"
                    label += f"_{tag}" if tag else ""
                    full_args = (f"{args} --states {state} --chains {chains[regime_name]} --shares {shares} "
                                 f"--shuffle-seed {label}")
                    calls.append((gpu, (full_args, commit, group, label, module)))
    handles = [(label_args[3], peer_partial_remote.with_options(gpu=gpu).spawn(*label_args))
               for gpu, label_args in calls]
    for label, handle in handles:
        try:
            files = handle.get()
        except Exception as error:
            print("failed:", label, repr(error)[:300], flush=True)
            continue
        for name, data in files.items():
            (directory / name).parent.mkdir(parents=True, exist_ok=True)
            (directory / name).write_bytes(data)
            print("wrote", directory / name, flush=True)
