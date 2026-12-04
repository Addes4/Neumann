"""Run the benchmark on a Modal GPU.

    modal run modal_app.py::smoke                      # GPU kernel tests on a T4
    modal run modal_app.py --gpu T4 --args "--profile t4"
    modal run modal_app.py --gpu H100 --args "--profile h100"

Results come back into ./results/. Model downloads are cached in a Modal volume.
"""

import shlex
import subprocess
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
IGNORE = [".venv", ".git", "results", "**/__pycache__", ".pytest_cache"]
smoke_image = base.add_local_dir(".", "/repo", ignore=IGNORE)
full_image = full.add_local_dir(".", "/repo", ignore=IGNORE)
cache = modal.Volume.from_name("neumann-cache", create_if_missing=True)


@app.function(gpu="T4", image=smoke_image, timeout=900)
def smoke_remote() -> str:
    subprocess.run(["nvidia-smi"], check=False)
    r = subprocess.run(["python", "-m", "pytest", "-q", "-x", "tests/"], cwd="/repo", capture_output=True, text=True)
    return r.stdout[-6000:] + r.stderr[-3000:]


@app.local_entrypoint()
def smoke():
    print(smoke_remote.remote())


@app.function(gpu="T4", image=full_image, timeout=3 * 3600, memory=65536, cpu=8, volumes={"/cache": cache})
def bench_remote(args: str, commit: str = "") -> dict:
    env = {"HF_HOME": "/cache/hf", "NEUMANN_CACHE": "/cache/neumann", "PYTHONUNBUFFERED": "1",
           "NEUMANN_GIT_COMMIT": commit}
    import os

    env = {**os.environ, **env}
    cmd = ["python", "-m", "neumann.bench", *shlex.split(args), "--out", "/tmp/results"]
    subprocess.run(cmd, cwd="/repo", env=env, check=False)
    cache.commit()
    return {p.name: p.read_bytes() for p in Path("/tmp/results").glob("*") if p.is_file()}


@app.local_entrypoint()
def main(gpu: str = "T4", args: str = "--profile t4"):
    commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    dirty = subprocess.run(["git", "status", "--porcelain", "neumann"], capture_output=True, text=True).stdout.strip()
    files = bench_remote.with_options(gpu=gpu).remote(args, commit + ("-dirty" if dirty else ""))
    out = Path("results")
    out.mkdir(exist_ok=True)
    for name, data in files.items():
        (out / name).write_bytes(data)
        print("wrote", out / name)
