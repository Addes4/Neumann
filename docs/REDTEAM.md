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

Started 2026-12-05 11:19 Europe/Stockholm. Initial H100 quick validation passed; full-size measurements in progress.
This branch does not publish `results/latest.json` or change the README headline.
Adrian extended the cutoff to 13:15 for GPUs and 13:30 for the deliverable.

## Ideas selected in the first ten minutes

| Idea | Why it might work / limitation | Decision |
|---|---|---|
| Masked partial compression | Keep a pre-masked raw prefix, compress only the raw tail and regenerate that tail's mask on demand. Unlike partial offload, misses stay in HBM. Existing partial compression lacks the cooperative fetch path. Count prefix, compressed tail, codebooks and exceptions. | Build first. |
| Eight-lane cooperative decode | Each lane decodes four bf16 values rather than eight; fewer live values and shorter per-lane decoder dependencies may offset extra shuffles and threads. Honest must get the same layout. | Build. |
| CPU/GPU masked hybrid | Independent chains can run over already-masked host bytes while GPU decodes compressed raw bytes. The existing masked suite does not tune this hybrid. Host CPU is free under the rules, but H100 may leave little useful CPU share. | Candidate after kernel validation. |
| Pre-mask sign/mantissa payload | Store sign/mantissa already masked and regenerate only exponent-mask bits while decoding. Still needs each mask word, so likely saves XOR/repacking but not mask arithmetic. | Defer pending stronger candidates. |
| Cache decoded lines on demand | A challenge-local GPU cache can avoid repeat decoding, but random reads over a state much larger than L2 have low reuse; tags, atomics and cache storage reduce savings. A cache may not retain nonce-specific answers. | Defer. |
| Omit a tiny region and guess it is untouched | Could probabilistically pass with missing bytes, but does not always return bit-exact y, contrary to this task's correctness requirement. | Reject as a valid attack; note threat-model issue below. |
| Algebraically shortcut the hash / cancel chains | Chain seeds depend on an unknown nonce and every fetched word enters an invertible nonlinear finalizer; no exact shortcut found. XOR output alone does not permit skipping chains with known answers. | No implementation. |
| Posted-write CPU chain migration | Avoid GPU-initiated PCIe reads by queueing stalled chains to host workers. Potentially stronger offload, but persistent synchronization and host atomics are too risky for the time budget. | Defer. |
| Grace/NVLink host memory / second GPU | Could change offload costs substantially, but not the rented H100-plus-host measurement, and another GPU violates scope. | Out of scope. |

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

CPU validation: `python -m pytest -q tests/` passed (262 passed, 29 GPU-only skips);
the CPU quick end-to-end benchmark also passed honest/reference and bulk-decode checks.
The nine new CPU tests cover unmasked and masked suffixes, including nonzero global offsets.
H100 quick validation passed, with per-nonce answer comparisons for every candidate and honest layout.
Saved file: `results/20261205T112215_redteam.json`. Targeted full-size measurements are running.
Quick measurements are validation only, not headline evidence.

The eight-lane layout did not improve bandwidth-regime performance in the quick run. It did improve
compressed latency-regime reads, but remained slower than honest. The full-size run retains both layouts
to test that observation rather than extrapolating from a truncated state.

A refinement keeps the infrequent suffix decoder in a non-inlined device function, aiming to reduce
the register pressure of the common raw-read path. It changes neither the representation nor accounting;
it passed GPU correctness but was slower in quick timing, so it is **not promoted to full-size runs**.
The saved kernel metadata explains why the intended register-pressure reduction did not happen:
the cold-path kernel uses more registers than the inline partial reader.
Source: `results/20261205T112535_redteam.json`.

The same cooperative-decoder idea is also being refined to 16 and 32 lanes, each doing less
decode work. This is a layout search within the existing candidate, not another attack family;
every new width gets an honest counterpart and independent NumPy GPU tests.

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
