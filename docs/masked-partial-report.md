# Masked partial offload at small shares

Result files:
- **run 1:** `results/20261205_H100_masked-partial-repeat.json` (SHA-256 `3bb7382cd33b8ad1e71a86e21283aea0c318531a5c01fdf261dcaf63b697dfd2`)
  - Immutable source `results/masked-partial/20261205T113023_H100_masked-partial/20261205T103033Z_h100_masked-partial_kv.json` (SHA-256 `55e08571093eea5783b4e3c8ca51fb638e2a7ce33075f7d96627855048915e2f`)
  - Immutable source `results/masked-partial/20261205T113023_H100_masked-partial/20261205T103033Z_h100_masked-partial_weights.json` (SHA-256 `49dac629d7021d66987dd2821c326715fca2cf3b2ee8886efab2d76956dcfcf1`)

## Largest measured host share meeting each deadline

D is the fastest measured all-GPU p99 at that state, regime and mask round. A share qualifies when its best tested layout has attack p95 ≤ the stated deadline.

**Largest common positive share passing across every measured masked case shown here:**

- D + 0 ms: **none**.
- D + 0.05 ms: **1%**.
- D + 0.5 ms: **1%**.

| run | state | R | regime | D | D+0.05 ms | D+0.5 ms |
|---|---|---:|---|---:|---:|---:|
| run 1 | kv | 1 | bandwidth | 1% | 1% | 1% |
| run 1 | kv | 1 | latency | none tested | 1% | 1% |
| run 1 | weights | 1 | bandwidth | 1% | 1% | 1% |
| run 1 | weights | 1 | latency | none tested | 1% | 1% |

“Largest measured” is limited to this grid, not an interpolated boundary or a claim that every smaller share passes. Raw-response audits pass: complete requested grid, exact answers, retained pairings, fresh timed nonces, source-byte hashes, line-rounded shares and independently recomputed timing percentiles.

### Stricter check: no observed deadline misses

This uses each layout's maximum saved response, not p95, and permits any tested layout. It answers “did every saved response pass?” without claiming every future response will pass.

| run | state | R | regime | D | D+0.05 ms | D+0.5 ms |
|---|---|---:|---|---:|---:|---:|
| run 1 | kv | 1 | bandwidth | none tested | none tested | 1% |
| run 1 | kv | 1 | latency | none tested | 1% | 1% |
| run 1 | weights | 1 | bandwidth | none tested | none tested | 1% |
| run 1 | weights | 1 | latency | none tested | 1% | 1% |

## Method and interpretation

Targeted H100 measurements, not a full sweep. Native cached Qwen state is split at a line boundary: the prefix remains on GPU and the tail is in mapped pinned host RAM. For R > 0, **both portions hold already-masked bytes**: masking is setup work, not challenge-time work. R=0 is the directly measured unmasked control. No codec or regeneration is used. Freed bytes use the harness's method-level state-buffer accounting: the separate honest reference allocation remains available for pairing. No secret workload or eviction is measured.

Before timing each point, three fresh nonces must match honest at the actual C and L, and a separate challenge must match NumPy. All CPU/GPU masked bytes are compared. Every timed attack is paired with honest on the same GPU and nonce, alternating order, using the existing 20 ms honest rewarm policy. Raw samples are saved. Layouts 1 and 4 are tested; latency also tests layout 32.

The zero-share split-reader row is a control, not an attack that frees memory. If it already misses the raw-reader deadline, a small positive share missing that deadline does not isolate the PCIe penalty: it also includes split-reader/compiler overhead. This experiment measures the existing implementation, not a lower bound on partial offload.

**Deadline:** D = the smallest all-GPU p99 among the tested layouts on this same GPU, including the zero-host-share split-reader control if it is faster, plus the explicitly labelled compute slack. Every candidate baseline has at least 100 samples, meeting the harness's p99 sample-count policy; actual counts are saved. The table uses attack p95 ≤ D (the existing partial-budget convention), not attack p5 or an assertion that every response passes. Slack 0.05 and 0.5 ms illustrate extra tolerance, including RTT uncertainty; no network latency was measured. A positive result is an observed attack budget, not a security upper bound. A failed tested layout/share does not rule out better attacks.

**Do not read this as “above X%, spot checks always catch it.”** A percentile crossing does not establish a deterministic detection boundary. The response-count column shows observed deadline acceptance, including occasional misses; finite samples cannot prove that every future challenge will pass or fail. Masking also does not itself add online cost to an attacker who stores already-masked host bytes.

The fastest attack layout is selected separately at each measured share by p95; all layout records remain in the JSON. Shares are percentages of the entire state, rounded to whole 64-byte lines. No sub-1% interpolation is used.

Paired Δ is the median per-nonce attack-minus-honest difference, using the fastest standalone raw-reader layout selected before the share scan. It diagnoses timing drift but does not replace the common deadline D.

One run is shown; all comparisons use its own same-GPU baselines.

## Per-point results

| run | state | R | regime | C | L | host share | best layout | n | honest D, ms | attack p95, ms | paired Δ, ms | ≤ D | ≤ D+0.05 ms | ≤ D+0.5 ms | responses ≤ D |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|---|---:|
| run 1 | kv | 1 | bandwidth | 270336 | 256 | 0% | 4 | 200 | 2.631838 | 2.620515 | +0.008438 | yes | yes | yes | 193/200 |
| run 1 | kv | 1 | bandwidth | 270336 | 256 | 0.1% | 4 | 200 | 2.631838 | 2.611692 | +0.005873 | yes | yes | yes | 196/200 |
| run 1 | kv | 1 | bandwidth | 270336 | 256 | 1% | 4 | 200 | 2.631838 | 2.599312 | -0.006587 | yes | yes | yes | 194/200 |
| run 1 | kv | 1 | latency | 8448 | 256 | 0% | 4 | 200 | 0.236910 | 0.240628 | +0.006185 | no | yes | yes | 149/200 |
| run 1 | kv | 1 | latency | 8448 | 256 | 0.1% | 4 | 200 | 0.236910 | 0.243032 | +0.010863 | no | yes | yes | 40/200 |
| run 1 | kv | 1 | latency | 8448 | 256 | 1% | 4 | 200 | 0.236910 | 0.264872 | +0.029276 | no | yes | yes | 0/200 |
| run 1 | weights | 1 | bandwidth | 270336 | 256 | 0% | 4 | 200 | 2.654822 | 2.622858 | +0.008544 | yes | yes | yes | 198/200 |
| run 1 | weights | 1 | bandwidth | 270336 | 256 | 0.1% | 4 | 200 | 2.654822 | 2.641827 | +0.005756 | yes | yes | yes | 193/200 |
| run 1 | weights | 1 | bandwidth | 270336 | 256 | 1% | 4 | 200 | 2.654822 | 2.610493 | -0.006430 | yes | yes | yes | 196/200 |
| run 1 | weights | 1 | latency | 8448 | 256 | 0% | 4 | 200 | 0.241933 | 0.245834 | +0.006289 | no | yes | yes | 182/200 |
| run 1 | weights | 1 | latency | 8448 | 256 | 0.1% | 4 | 200 | 0.241933 | 0.243444 | +0.010394 | no | yes | yes | 185/200 |
| run 1 | weights | 1 | latency | 8448 | 256 | 1% | 4 | 200 | 0.241933 | 0.263837 | +0.028947 | no | yes | yes | 0/200 |

## Provenance and reproduction

- `20261205_H100_masked-partial-repeat`: NVIDIA H100 80GB HBM3; GPU UUIDs `GPU-5f80a743-c88b-fa09-9a7e-010eed81c17f, GPU-dd28a314-4590-dd56-11e5-c86206c2c2dd`; code `3de1e459f747a148bd3d9ecc9a1b26f63303b4bb`; quick=False.
  - kv: 4227858432 bytes; source SHA-256 `aa862ce80ad0efe661fb05114e6b28c516c23903cfc28ef79a386ef8220e5e72`; cache=hit.
  - weights: 15231233024 bytes; source SHA-256 `48f0666d83ccf99bc7da55c6b4b520c7ece8f72f9dc3fede511ba329ac368228`; cache=hit.

Runner: `modal run --detach modal_app.py::masked_partial --args '--shares <comma-separated fractions> --mask-rounds <rounds> --runs 100 --honest-runs 200'` (run in the shell background; H100, 196608 MiB host memory, 16 CPUs). The function has a 15-minute ceiling and the child process a 14-minute ceiling.

Regenerate and audit this report with `python -m scripts.report_masked_partial <result files> --out docs/masked-partial-report.md`. `results/latest.json` and README headline blocks are not modified. No T4 extrapolation, certified acceptance probability, or bound against untested attacks is claimed.
