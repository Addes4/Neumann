# Overnight hand-off

## Status

- Working locally on `overnight`; no pushes or visibility changes.
- Hand-over preserved in commit `0518778` (configuration, instructions, scripts, T4 results and plots).
- Baseline verification: `.venv/bin/python -m pytest -q tests/test_core.py` passed.
- No active Neumann apps at start; unrelated deployed apps are untouched.

## Queue

### 0. Preserve hand-over — complete

The original T4 merge is `results/20261205T012518Z_Tesla-T4_t4_sharded14.json`.

### 1. T4 audit — in progress

- Original merge has no recorded errors or wrong timed answers, but it is incomplete: weights mask lacks
  R=4 and R=64, and other weights shards have fewer records than their KV counterparts.
- Re-pulled original volume group `20261204T235401_T4_t4_full`: still incomplete.
  Re-pull snapshot: `results/20261205T012952Z_Tesla-T4_t4_sharded14.json`.
- Added `neumann.audit` to check expected points, not just recorded errors. Missing:
  KV recompute; weights swap-in sweep; remaining weights partial compression and compressed+offload;
  weights R=4 and R=64 plus the R=16 bulk mask row.
- Fixed the honest-layout timing bug: identify honest by method name, not Python object identity.
  Alternative layouts now receive honest sampling and are not paired as cheaters.
- Added explicit run completion status, and made decode/mask correctness failures block timing.
- Added `--no-latest` to Modal sweep/pull so H100 and partial repair merges cannot replace the front-end T4
  file. Merge provenance now retains each shard's configuration and completion status.
- Verification so far: full local test suite passed (GPU suite skipped on laptop); CPU end-to-end running.
- Repeated honest records from partial shards still need review before generated p99 claims are reliable.
- Original merge's drift diagnostics are retained in its JSON; do not treat a narrow cross-GPU gap as a guarantee.

### 2. H100 — quick pull in progress

Group `20261204T235433_H100_h100_quick` pulled to
`results/quick/20261205T012944Z_H100-80GB-HBM3_h100_quick_sharded1.json`.
It contains only the KV honest shard; correctness passes, but no cheaters were validated. A new quick sweep
is required before a full run. Quick results are validation only.
No full H100 sweep launched yet (budget: at most two).

### 3–5. README, stronger cheaters, fairness review — pending

## Decisions and open items

- Keep `results/latest.json` on T4, including after H100 merges.
- Preserve historical result files rather than editing their measurements.
- Do not create `logs/overnight.done` until the queue and this hand-off are final.
