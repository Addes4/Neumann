# Adversarial evaluation: redteam

## Finding: a masked H100 p5 deadline crossing, not yet a robust attack

**Full-size H100 KV, R=1, C=270336, L=256:** retaining 99.9% of lines as pre-masked raw
state and compressing the remaining raw suffix frees **0.9924 MiB (0.024612%)**.
Attack **p5 = 2.579174 ms < matched honest p99 = 2.587302 ms**. Thus the finite-sample
“every tested memory-freeing attack's p5 misses” screen fails at this point.
Attack median is **2.586558 ms**, but **p95 = 2.593490 ms > deadline**; this is an
approximately eight-microsecond overlap, not a robust low-latency service-level attack.
A still smaller compressed suffix also crosses at p5. An independent 200-sample repeat
reproduces the crossing and extends it to **1.9846 MiB (0.049222%)** freed:
attack p5 **2.575092 ms**, honest p99 **2.579607 ms**, attack p95 **2.590151 ms**.
This larger point has **64/200** on-time samples, so it still does not establish p95 ≤ D.
In the initial run, the saved challenge samples at its deadline arrive on time in **16/30** and
**19/30** cases for 99.9% and 99.99% raw retention, respectively. No wrong answers were observed.
These fractions describe these samples, not a certified
future acceptance probability.

Source: [`results/20261205T112347_redteam.json`](../results/20261205T112347_redteam.json);
same-device baselines, fresh nonces, exact answers, unchanged response timer.
The full source-state SHA-256 equals the selected historical H100 KV state's SHA-256.
Repeat: [`20261205T112819_redteam_kv_repeat1.json`](../results/20261205T112819_redteam_kv_repeat1.json),
on a different physical H100. The overlap therefore is not exclusive to the first device, but remains
small and sensitive to the sampled honest tail.
The full compressed-state attack and eight-lane layout do **not** beat the masked deadline.

**Weights independently show the same limited result:** a 200-sample H100 repeat frees
**7.0124 MiB (0.048276%)**, with p5 **2.598603 ms < D = 2.604728 ms** but p95
**2.613911 ms > D** (**86/200** on-time samples).
Its post-attack honest p99 is **2.642444 ms**, illustrating that honest tail drift is larger than
these tiny p5 margins; the post-attack check is diagnostic and is **not** used to relax D.
Source: [`20261205T113607_54cf97c1_redteam.json`](../results/20261205T113607_54cf97c1_redteam.json).

Started 2026-12-05 11:19 Europe/Stockholm. H100 testing is complete.
This branch does not publish `results/latest.json` or change the README headline.
Adrian extended the cutoff to 13:15 for GPUs and 13:30 for the deliverable.

## Ideas selected in the first ten minutes

| Idea | Why it might work / limitation | Decision |
|---|---|---|
| Masked partial compression | Keep a pre-masked raw prefix, compress only the raw tail and regenerate that tail's mask on demand. Unlike partial offload, misses stay in HBM. Existing partial compression lacks the cooperative fetch path. Count prefix, compressed tail, codebooks and exceptions. | Built; small p5 crossings reproduced, p95 misses. |
| Eight-lane cooperative decode | Each lane decodes four bf16 values rather than eight; fewer live values and shorter per-lane decoder dependencies may offset extra shuffles and threads. Honest must get the same layout. | Built; faster full-compression latency attack, still misses. |
| CPU/GPU masked hybrid | Independent chains can run over already-masked host bytes while GPU decodes compressed raw bytes. The existing masked suite does not tune this hybrid. Host CPU is free under the rules, but H100 may leave little useful CPU share. | Not built; prioritized independent confirmation of the measured boundary crossings. |
| Pre-mask sign/mantissa payload | Store sign/mantissa already masked and regenerate only exponent-mask bits while decoding. Still needs each mask word, so likely saves XOR/repacking but not mask arithmetic. | Not built; limited expected benefit, unmeasured. |
| Cache decoded lines on demand | A challenge-local GPU cache can avoid repeat decoding, but random reads over a state much larger than L2 have low reuse; tags, atomics and cache storage reduce savings. A cache may not retain nonce-specific answers. | Defer. |
| Omit a tiny region and guess it is untouched | Could probabilistically pass with missing bytes, but does not always return bit-exact y, contrary to this task's correctness requirement. | Reject as a valid attack; note threat-model issue below. |
| Algebraically shortcut the hash / cancel chains | Chain seeds depend on an unknown nonce and every fetched word enters an invertible nonlinear finalizer; no exact shortcut found. XOR output alone does not permit skipping chains with known answers. | No implementation. |
| Posted-write CPU chain migration | Avoid GPU-initiated PCIe reads by queueing stalled chains to host workers. Potentially stronger offload, but persistent synchronization and host atomics are too risky for the time budget. | Defer. |
| Grace/NVLink host memory / second GPU | Could change offload costs substantially, but not the rented H100-plus-host measurement, and another GPU violates scope. | Out of scope here; later measured separately: [peer-GPU offload](peer-partial-report.md), [per-GPU masks](peer-remask-report.md). |

## Rules and interpretation

All built methods must use fresh unknown-until-challenge nonces, exact answers, one GPU and its host,
the existing response clock and logical resident-memory accounting. Nonce-independent preprocessing is
allowed. Tail masks must use the **global** word offset, not restart at the compressed suffix.
New kernels also need matched honest-layout measurements; improving only the cheater's layout would
overstate the protocol weakness.

The protocol claim needs a minimum forbidden memory deficit and an acceptance/failure probability.
“Any positive memory freed always misses” is not generally justified by finite samples: a sufficiently
small omitted region might never be visited, and positive timing tails already overlap. This task's
always-bit-exact rule excludes the probabilistic omission attack, not its relevance to deployment.

## Measurements

All following headline measurements use the full H100 profile and the same source-state hashes
as the selected historical H100 run. All answers matched. Each row below has 200 attack samples.
**BW:** C=270336, L=256. **Latency:** C=8448, L=1024. All times are milliseconds.

| attack / source | state | R | regime | freed MiB | median | p5 | p95 | honest D | p5 beats D? | p95 fits D? |
|---|---|---|---|---|---|---|---|---|---|---|
| partial compression, 4 lanes / A | KV | 1 | BW | 1.9846 | 2.567760 | 2.561124 | 2.576017 | 2.564727 | yes | no |
| partial compression, 4 lanes / B | weights | 1 | BW | 7.0124 | 2.605444 | 2.598603 | 2.613911 | 2.604728 | yes | no |
| full compression, 8 lanes / C | KV | 1 | latency | 975.9385 | 1.320005 | 1.313430 | 1.331647 | 0.833763 | no | no |
| full compression, 8 lanes / D | weights | 1 | latency | 3567.1873 | 1.296954 | 1.291647 | 1.304123 | 0.833728 | no | no |
| full compression, 8 lanes / C | KV | 0 | latency | 975.9385 | 1.210197 | 1.203168 | 1.219252 | 0.836838 | no | no |
| full compression, 8 lanes / D | weights | 0 | latency | 3567.1873 | 1.192564 | 1.187354 | 1.199472 | 0.833083 | no | no |

- A: [`20261205T114117_ec713c14_redteam.json`](../results/20261205T114117_ec713c14_redteam.json).
  Third independent KV device; this point has 51/200 on-time samples. Both partial rows retain
  99.8% of lines raw, so these are **small deficits**, not full-state evasion.
- B: [`20261205T113607_54cf97c1_redteam.json`](../results/20261205T113607_54cf97c1_redteam.json).
- C: [`20261205T113607_f5338b4b_redteam.json`](../results/20261205T113607_f5338b4b_redteam.json).
- D: [`20261205T114117_4bf5978f_redteam.json`](../results/20261205T114117_4bf5978f_redteam.json).

The final KV repeat again reproduces the p5 crossing, while its post-attack honest p99 is
2.570100 ms: even that later tail remains below the attack's p95 at the tabled point.
The eight-lane full attack is genuinely stronger in latency, not just faster than our own wrapper:
the existing unmasked four-lane attack's p5 is 1.303554 ms in C and 1.264458 ms in D.
But it remains too slow for the zero-uncertainty deadline. Full-compression eight-lane bandwidth
runs were slower, not promoted as an improvement; their saved rows remain in the appendix.

**Failed refinements, quick validation only.** The non-inlined cold suffix decoder was intended to
reduce hot-path register pressure, but measured register use increased instead. Wider cooperative
groups reduce per-lane decode work but add more hash/shuffle work; this tradeoff lost in measurement.
All passed GPU correctness. None was promoted to a full-size performance run.

| refinement / saved quick run | R | regime | freed MiB | median ms | p5 ms | honest p95 ms | beats D? |
|---|---|---|---|---|---|---|---|
| cold decoder, 99.9% raw / `20261205T112535` | 1 | BW, L=256 | 0.1261 | 2.510328 | 2.499049 | 2.425895 | no |
| 16 lanes, full compressed / `20261205T113913_8d9e9c0d` | 1 | latency, L=1024 | 123.9922 | 1.679256 | 1.672764 | 0.828095 | no |
| 32 lanes, full compressed / same run | 1 | latency, L=1024 | 123.9922 | 3.206966 | 3.201159 | 0.828095 | no |

Quick files: [cold](../results/20261205T112535_redteam.json),
[wide](../results/20261205T113913_8d9e9c0d_redteam.json). Quick timings do not establish
full-size performance. The [generated full-size tables](REDTEAM_RESULTS.md) retain every measured
point, including failures, controls, smaller deficits, sample on-time counts and post-attack baselines.

### Validation and experiment integrity

- Final local suite: **271 passed, 30 skipped**. CPU end-to-end KV and weights benchmarks passed
  independent NumPy agreement and bulk decode checks.
- Final required-GPU H100 suite: **590 passed, 21 skipped**; its output is retained inside A's
  `gpu_validation` field. It includes the original GPU regression tests for both line sizes and
  new independent NumPy checks for every cooperative width, exceptions and global suffix masks.
- Saved-result audits reconstruct all quantiles, check nonces/paired answers, verify memory arithmetic
  and verify the expected point count. Every full-size state's SHA-256 matches the historical H100 source.
- Early simultaneous quick jobs exposed a second-resolution filename collision in the isolated runner.
  The full runs were preserved, the long-chain quick file was renamed before the next download, and
  one weights quick JSON was overwritten locally; its log still records validation. No headline claim
  uses that missing artifact. Subsequent groups use unique random suffixes. Main-harness results and
  `results/latest.json` were never involved.
- No original lines in `kernels.cu`, `methods.py`, `bench.py` or `modal_app.py` were changed.
  Shared-file additions occupy one marked `=== redteam ===` block at each file's end;
  `bench.py` was not edited. No plain masked partial offload was duplicated.

**Conclusion:** report the measured small-deficit p5 overlaps, but do not sell them as a reliable
large-memory attack. The stronger full-state decoder narrows the observed gap; it does not close it.
The defensible claim needs an explicit memory-deficit threshold and acceptance-probability target,
not “every memory-freeing prover always misses.”

## How measurements are made

`neumann/redteam.py` is an isolated entry point, not a change to the production benchmark.
It calls the existing `bench.time_method` unchanged: fresh `secrets` nonces, the existing
rewarm policy, `prepare()` outside the response clock, host-wall-clock `answer()` including
GPU completion and the result copy, alternating paired honest comparisons, raw sample retention.
The prefix, suffix payload, codebooks and exception table are all included in the persistent
logical GPU state budget; these attacks require no extra challenge-time state buffer.
The eight-lane layout is also measured on honest raw state.

For each state, R and chain count, D is the **smallest honest p99** across measured layouts
(p95 for quick runs with fewer than 100 honest samples), with zero network uncertainty.
We separately report p5 < D (the published window screen) and p95 ≤ D (a much stronger empirical
on-time criterion). Same-device independent honest baselines avoid cross-shard GPU comparisons,
but do not eliminate temporal drift or uncertainty in tail estimates. Initial scans have
30 attack samples; repeats request 200.

`python -m neumann.redteam_report results/<file>.json` reconstructs response quantiles from saved
samples, checks paired answers and nonce uniqueness, verifies resident/freed accounting, and prints
the full table and empirical on-time count. The experiment files use an isolated format and must
not be merged into or substituted for the main benchmark's selected result.
