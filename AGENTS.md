# Neumann: working notes for coding agents (Claude Code, Codex, OpenCode)

What we're building and why: `docs/PRD.md`. Design decisions so far: `docs/PLAN.md`. Submission is Sat 5 Dec 16:00.

## Fast loop: use the smallest step that answers the question

| Step | Command | Time |
|---|---|---|
| CPU tests | `.venv/bin/python -m pytest -q tests/test_core.py` | < 1 s |
| CPU bench, end to end (timings meaningless) | `.venv/bin/python -m neumann.bench --profile cpu --quick --out /tmp/nm` | ~15 s |
| GPU kernel tests | `modal run modal_app.py::smoke` | ~2 min |
| GPU check of one change | `modal run modal_app.py::quick --args "--states kv --phases sweep --methods honest,compress_perread"` | ~2–3 min |
| GPU quick run, everything, in parallel | `modal run --detach modal_app.py::sweep --quick --states kv` | ~3.5 min (measured, 6 T4s) |
| Full headline run, in parallel (14 T4s) | `modal run --detach modal_app.py::sweep` | ~10 min for most shards (measured); weights mask shards take longer |
| Re-run only some shards | `modal run --detach modal_app.py::sweep --only kv-offload,partial` | |
| Fetch and merge results (also mid-run) | `modal run modal_app.py::pull` (latest) or `--group <name>` | ~10 s |
| H100 | `modal run --detach modal_app.py::sweep --gpu H100 --profile h100 --memory 196608 --cpu 16` | |

`bench.py` flags for narrowing a run: `--states kv|weights`, `--phases calib,sweep,partial,mask,recompute`,
`--methods a,b`, `--quick`. Correctness checks always run first.

## Rules

- **Never block on a GPU run.** Start sweeps so the shell returns at once:
  `nohup modal run --detach modal_app.py::sweep ... > logs/<name>.log 2>&1 &` (Claude Code: `run_in_background`).
  Keep working, then check `tail logs/<name>.log`, `modal app list`, or `pull`. Shards save to the `neumann-results` volume every 30 s, so a dropped terminal loses
  nothing: `pull` merges whatever is there.
- **Escalate in order**: CPU tests → CPU bench → GPU `quick` → full `sweep`. Never start a full run to test a change.
- Only full sweeps (and `main`) write `results/latest.json`; the Lovable front end reads it, so keep its keys stable
  (`report.RECORD_KEYS`). Quick runs go to `results/quick/`, shards to `results/shards/` (both gitignored).
- Run `modal app list` before starting a run, so you don't start a duplicate. Stop runs you no longer need with
  `modal app stop <app-id>`. Watch a run with `modal app logs <app-id>`.
- New sweep method: add it to `SWEEP_METHODS` and `make_method` in `bench.py`. The sweep gives methods that are in no
  family an `other` shard automatically; add a `FAMILIES` entry in `modal_app.py` if it deserves its own.
- Every number in the README, plots or chat comes from a saved run in `results/`. Never type numbers in by hand.
- Commit at each working checkpoint (small commits). Don't push or change repo visibility unless asked.
- Decide details yourself and write down what you chose. Ask only when a choice changes what the result means.

## Sharded runs: what changes

`sweep` splits one run by state and method family (`FAMILIES` in `modal_app.py`); each shard runs in its own container
on its own GPU. Every shard proves correctness first and pairs each cheater run with an honest run on the same GPU and
nonce, so cheater-vs-honest differences don't depend on which GPU a shard got. The window edges (honest p99 vs cheater
p5) do compare records from different physical GPUs of the same model; the merged JSON says so under `sharded`, and
every record carries its `shard` and `gpu_uuid`. For a single-GPU headline run, use `main`.

## Layout

```
neumann/kernels.cu   hash, chain walk, state readers, kernels (NVRTC for GPU, host C++ for CPU mode)
neumann/ref.py       NumPy reference of f: every method is checked against it
neumann/backend.py   GPU (CuPy) and CPU (ctypes) backends
neumann/state.py     real model state: KV cache from real text, bf16 weights (cached per config)
neumann/codec.py     bf16 random-access codec + compression ratios
neumann/methods.py   honest prover and every cheater
neumann/bench.py     CLI: correctness, then timing; writes results JSON
neumann/merge.py     merges shard JSONs into one result
neumann/report.py    window analysis + plots, from saved results only
modal_app.py         Modal runners: smoke, quick, sweep, pull, main
```
