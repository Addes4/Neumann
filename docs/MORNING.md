ACCESS OK: Modal app listing and `neumann-results` volume listing work; local commits on `overnight` work;
the `.venv` test suite passes. No login, credential or permission blocker (Adrian's access check).

# Overnight hand-off

## Status

- Working locally on `overnight`; no pushes or visibility changes.
- H100 budget: first full sweep finished; second/final full sweep is running. Do not start a third full sweep.
- `results/latest.json` still holds the historical T4 merge; the complete replacement is running.
  Do not treat the historical file as a complete headline measurement.
- Next: audit the complete T4 replacement and final H100 when they finish, then generate README/plots
  from those results and finish the hand-off.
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
- Verification: full local test suite passed (GPU suite skipped on laptop); CPU end-to-end
  `logs/cpu-timing-policy/20261205T013029Z_cpu_cpu_quick.json` completed without errors, failed checks or wrong
  answers. CPU timings are not evidence about GPU speed.
- Report selection now chooses a designated primary honest shard per layout instead of cherry-picking a
  duplicate physical GPU, preferring adequate sample counts. Tables label actual edge statistic and n.
- Corrected the interpretation of attack costs in report generation: measured attacks provide upper bounds
  on the optimal attack cost, not lower bounds/security guarantees. Historical JSON text remains historical.
- Modal runner now propagates nonzero subprocess exits rather than silently returning incomplete files.
- Original merge's drift diagnostics are retained in its JSON; do not treat a narrow cross-GPU gap as a guarantee.

### 2. H100 — quick pull in progress

Group `20261204T235433_H100_h100_quick` pulled to
`results/quick/20261205T012944Z_H100-80GB-HBM3_h100_quick_sharded1.json`.
It contains only the KV honest shard; correctness passes, but no cheaters were validated. A new quick sweep
is required before a full run. Quick results are validation only.
No full H100 sweep launched yet (budget: at most two).

New H100 quick sweep is running:
`20261205T023302_H100_h100_quick_overnight-validation`,
app `ap-kKoAzjUPERIwK0FT9a5Ndw`, log `logs/h100-validation-quick.log`.
The concurrent T4 quick failed before starting GPU work because growing `logs/` files were included in
Modal's source upload. Added `logs` to the upload ignore list; retry only the T4 quick.

Update: H100 validation finished and `neumann.audit` passes every shard.
Merged validation file:
`results/quick/20261205T013505Z_H100-80GB-HBM3_h100_quick_sharded12.json`.
Atomic-save CPU check also passed:
`results/quick/cpu-atomic/20261205T013528Z_cpu_cpu_quick.json`.
Ready for the first full H100 run.

First full H100 sweep is now running (one of at most two full sweeps):
`20261205T023557_H100_h100_overnight-full1`, app `ap-EVCW1QwjbbRHeGc14ohAXe`,
log `logs/h100-full1.log`. It uses `--no-latest`, so T4 stays on the front end.
The T4 policy quick retry is group `20261205T023359_T4_t4_quick_overnight-policy`,
app `ap-4hFEYTSVquHHaEXIedae6B`, log `logs/t4-policy-quick-retry.log`.

### 3. README — narrative updated; final measured blocks pending repair

Corrected attack-bound direction, clarified logical VRAM accounting, cross-device windows, sample-count
limits, workload labels and reproducible sharded commands. Added generated plot links and collapsible audit
tables. Headline/table generation awaits complete measurements.

### 4–5. Stronger cheaters and fairness review — pending

Candidate in development: four-lane per-read compressed decode and mask regeneration, with scalar methods
retained as comparisons. Each lane decodes a separate quarter-line, then shares the same cooperative hash
kernel as honest. Also adds the cooperative honest layout to masked baselines. Local tests compile/pass;
CPU end-to-end and GPU validation are required before any full run of these changes.
Two read-only review subagents are examining fairness and independent stronger-attack ideas; they do not
edit the main agent's files or start GPU runs.

Candidate checkpoint `5f38bda`: CPU candidate run
`results/quick/cpu-cooperative/20261205T013737Z_cpu_cpu_quick.json` passed.
GPU kernel suite passed in `logs/cooperative-gpu-smoke.log`, including cooperative scalar/masked decode,
partial warps and per-chain output checks. Next: real-state GPU quick before full-size candidate runs.
The older T4 policy quick also completed and all its expected shard points pass audit:
`results/quick/20261205T013930Z_Tesla-T4_t4_quick_sharded3.json`.

New state-content provenance passed CPU end to end:
`results/quick/cpu-provenance/20261205T013916Z_cpu_cpu_quick.json`.
Future states carry `sha256`, and records retain `source_state_sha256` (raw source bytes, before masking).
Merge validation now checks schema/profile/quick/item size and state model/size/dtype/hash consistency,
retains per-shard state metadata, and explicitly marks legacy/mixed missing hashes as identity unknown.

Independent-review fixes now implemented (GPU validation next):
- Whole-sweep launch manifests persisted locally and to the volume before GPU calls; incomplete/missing,
  restricted or unknown groups cannot auto-publish `latest.json`.
- Known incompatible states, line sizes, profiles or mask seeds block combined windows/budgets.
- Only positive memory-saving attacks qualify for edges/budgets; median and tail honest choices are separate.
- Required-GPU smoke cannot silently skip compilation failures.
- Versioned cache keys include micro-batch layout; metadata is validated. New builds record model revision
  and KV token hash; content hashes cover the actual native bytes.
- Added already-masked host CPU/zero-copy attacks, GPU bulk decode+mask, and a zero-prefix compressed-reader
  wrapper experiment (`compress_split`) prompted by a large compiler-path discrepancy in the H100 quick
  measurements. No predicted speedup is claimed.
- Hybrid tuning now includes CPU-heavy shares and the CPU-only endpoint, instead of stopping at the old
  scan boundary.
- Bulk zstd decompression worker count is explicit and recorded.

Final CPU policy/candidate audit passed:
`results/quick/cpu-final-policy/20261205T014531Z_cpu_cpu_quick.json`.
Full local suite passes; new GPU quicks will validate the combined snapshot before full T4 replacement.
The first H100 mid-run pull found no recorded errors in the snapshots, but several shards were still
running/missing; it remains explicitly partial and has not changed `latest.json`.

Combined candidate checkpoint `23e1665` is under GPU validation:
- T4: group `20261205T024733_T4_t4_quick_overnight-candidates`,
  app `ap-adEQcKUz1NYTrKCKUATrVq`, `logs/t4-candidates-quick.log`.
- H100: group `20261205T024733_H100_h100_quick_overnight-candidates`,
  app `ap-4WIXTLWf7xs5CQyOCFtdwt`, `logs/h100-candidates-quick.log`.
- Required-GPU smoke: app `ap-PFEDciS4B6crrup58vUFKK`, `logs/final-policy-gpu-smoke.log`.
These quicks cover compression, CPU/hybrid, and masked families, not headline performance.

Two further scoped improvements are being implemented in parallel before the final full sweeps:
independent mask words in one loop (applied equally to generation/streaming/bulk and the smart reader),
and retention of raw timed nonces/answers/timings for auditability. Both require checks before use.
No second full H100 sweep has been started.

The H100 combined candidate quick passed its complete group audit, with no missing shards, failed checks,
wrong answers or recorded errors. The same-configuration `compress_split` experiment and cooperative
decoder both produce exact answers; keep both in the full sweep rather than assuming scalar decode is
representative. Required-GPU smoke for `23e1665` also passed.

The next snapshot retains per-response nonce/answer/timing samples and checks recorded percentiles against
them during audit; this supports independent reproduction of individual responses. Known incompatible
results no longer generate comparison plots, and quick/incomplete sweeps cannot fill README headline blocks.

T4 combined candidate group also passed its complete group audit. Raw-sample CPU end-to-end check and
quantile reproduction audit passed:
`results/quick/cpu-samples/20261205T015318Z_cpu_cpu_quick.json`.
Mask-loop ILP changes compile in the CPU build and pass local tests; their CUDA validation is next.

The first full H100 run finished:
`results/20261205T015734Z_H100-80GB-HBM3_h100_sharded14.json`.
All its individual shard coverage/correctness audits pass, with no recorded errors or wrong timed answers.
It predates the persisted-manifest/hash/raw-sample protocol and the stronger masked attacks, so the merge is
explicitly legacy and not auto-publishable. The final H100 sweep will use the stronger, fully audited harness.

Mask-loop required-GPU smoke passed (including tail lengths, wrapping word indices, nonstandard round
counts and per-chain outputs); log `logs/mask-ilp-gpu-smoke.log`. Full-size use still waits for the current
T4/H100 real-state quicks at every requested mask round.

Review notes started in `docs/FAIRNESS.md`. Deliberate wording correction: the addendum calls measured attack
costs a lower bound, but this is mathematically reversed. README/report now avoid implying a security
lower bound; stronger attacks can close any observed window.

Merge repair support now requires explicit `--replace-shards` and replacement files last. New saves are
atomic, and merged configs union swept values rather than inheriting only one mask shard's rounds.

## Decisions and open items

- Final headline sweep source is checkpoint `dc79720`; both started only after CPU, required-GPU smoke,
  candidate quicks and every-round mask quicks passed:
  - T4 group `20261205T030103_T4_t4_overnight-final`, app `ap-8nX61fohFEKpx6r8qtbm9T`,
    log `logs/t4-final.log`.
  - H100 group `20261205T030103_H100_h100_overnight-full2-final`, app `ap-PsHOLICAMQviVx7QD4ee4d`,
    log `logs/h100-full2-final.log`; `--no-latest` is persisted in its manifest.
- A further isolated exceptional-line raw-fallback codec prototype passed CPU round-trip tests, including
  all bf16 bit patterns. It replaces per-value exception hashes with raw fallback lines, at a possible
  memory cost. GPU tooling is being prepared in separate files; it is NOT part of current headline sweeps
  and no speedup is claimed. Keep any follow-up experiment separate until measured.
- Isolated GPU tooling is now CPU-tested: `neumann/codec_lines_gpu.py`,
  `experiments/codec_lines_app.py`, `tests/test_codec_lines_gpu.py`. It reads existing cached native state
  without downloading/building a model, verifies full decoded equality and paired timed answers, and
  never writes `latest.json`. GPU tests must pass before its real-state quick experiment.
- Merge snapshots now use finer-grained IDs and atomic JSON/latest replacement, so an overlapping pull
  cannot expose a half-written front-end file. Tests cover both blocked legacy publication and eligible
  atomic replacement.
- The final T4 mid-run pull is still partial: the scheduler is starting its shards gradually. No complete
  result has been promoted; snapshots received so far pass their saved-sample checks. Do not confuse
  missing/not-yet-started shards with completed coverage.
- Intermediate merged snapshots were moved to `logs/interim/`; original shard files and manifests remain
  under `results/shards/`. Final measured archives remain in `results/`.

- Keep `results/latest.json` on T4, including after H100 merges.
- Preserve historical result files rather than editing their measurements.
- Do not create `logs/overnight.done` until the queue and this hand-off are final.
