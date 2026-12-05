# Masked partial offload at small shares

Result files:
- **run 1:** `results/20261205_H100_masked-partial-small-shares.json` (SHA-256 `cbeb8e0b9692df11805020d82c277a68ec8dd90dd63397a8c95650df5ac80a83`)
  - Immutable source `results/masked-partial/20261205T112243_H100_masked-partial/20261205T102252Z_h100_masked-partial_kv.json` (SHA-256 `8209fe7332706bb1ef66bb05c130050f4f4ec65711648d69d32430486739133e`)
  - Immutable source `results/masked-partial/20261205T112243_H100_masked-partial/20261205T102251Z_h100_masked-partial_weights.json` (SHA-256 `221d389dc907d6d1b11311113bdc97a150d685ea0cbbf6a09a02bee3bf2177db`)
- **run 2:** `results/20261205_H100_masked-partial-repeat.json` (SHA-256 `3bb7382cd33b8ad1e71a86e21283aea0c318531a5c01fdf261dcaf63b697dfd2`)
  - Immutable source `results/masked-partial/20261205T113023_H100_masked-partial/20261205T103033Z_h100_masked-partial_kv.json` (SHA-256 `55e08571093eea5783b4e3c8ca51fb638e2a7ce33075f7d96627855048915e2f`)
  - Immutable source `results/masked-partial/20261205T113023_H100_masked-partial/20261205T103033Z_h100_masked-partial_weights.json` (SHA-256 `49dac629d7021d66987dd2821c326715fca2cf3b2ee8886efab2d76956dcfcf1`)

## Largest measured host share meeting each deadline

Audited **310 records**, **40000 saved response samples** and **30000 additional paired honest timings**; all answers match.

D is the fastest measured all-GPU p99 at that state, regime and mask round. A share qualifies when its best tested layout has attack p95 ≤ the stated deadline.

**Largest common positive share passing across every measured masked case shown here:**

- D + 0 ms: **none**.
- D + 0.05 ms: **1%**.
- D + 0.5 ms: **1%**.

| run | state | R | regime | D | D+0.05 ms | D+0.5 ms |
|---|---|---:|---|---:|---:|---:|
| run 1 | kv | 0 | bandwidth | 1% | 1% | 1% |
| run 1 | kv | 0 | latency | none tested | 1% | 1% |
| run 1 | kv | 1 | bandwidth | 0.5% | 1% | 1% |
| run 2 | kv | 1 | bandwidth | 1% | 1% | 1% |
| run 1 | kv | 1 | latency | none tested | 1% | 1% |
| run 2 | kv | 1 | latency | none tested | 1% | 1% |
| run 1 | kv | 4 | bandwidth | 1% | 1% | 1% |
| run 1 | kv | 4 | latency | none tested | 1% | 1% |
| run 1 | weights | 0 | bandwidth | 1% | 1% | 1% |
| run 1 | weights | 0 | latency | none tested | 1% | 1% |
| run 1 | weights | 1 | bandwidth | 1% | 1% | 1% |
| run 2 | weights | 1 | bandwidth | 1% | 1% | 1% |
| run 1 | weights | 1 | latency | none tested | 1% | 1% |
| run 2 | weights | 1 | latency | none tested | 1% | 1% |
| run 1 | weights | 4 | bandwidth | 1% | 1% | 1% |
| run 1 | weights | 4 | latency | none tested | 1% | 1% |

“Largest measured” is limited to this grid, not an interpolated boundary or a claim that every smaller share passes. A passing endpoint leaves the boundary above it unbracketed. Raw-response audits pass: complete requested grid, exact answers, retained pairings, fresh timed nonces, source-byte hashes, line-rounded shares and independently recomputed timing percentiles.

### Stricter check: no observed deadline misses

This uses each layout's maximum saved response, not p95, and permits any tested layout. It answers “did every saved response pass?” without claiming every future response will pass.

| run | state | R | regime | D | D+0.05 ms | D+0.5 ms |
|---|---|---:|---|---:|---:|---:|
| run 1 | kv | 0 | bandwidth | none tested | 0.025% | 1% |
| run 1 | kv | 0 | latency | none tested | 1% | 1% |
| run 1 | kv | 1 | bandwidth | none tested | none tested | 0.5% |
| run 2 | kv | 1 | bandwidth | none tested | none tested | 1% |
| run 1 | kv | 1 | latency | none tested | 0.5% | 1% |
| run 2 | kv | 1 | latency | none tested | 1% | 1% |
| run 1 | kv | 4 | bandwidth | none tested | none tested | 1% |
| run 1 | kv | 4 | latency | none tested | 1% | 1% |
| run 1 | weights | 0 | bandwidth | 0.5% | 1% | 1% |
| run 1 | weights | 0 | latency | none tested | 1% | 1% |
| run 1 | weights | 1 | bandwidth | none tested | 0.25% | 1% |
| run 2 | weights | 1 | bandwidth | none tested | none tested | 1% |
| run 1 | weights | 1 | latency | none tested | 0.25% | 1% |
| run 2 | weights | 1 | latency | none tested | 1% | 1% |
| run 1 | weights | 4 | bandwidth | none tested | none tested | 1% |
| run 1 | weights | 4 | latency | none tested | 1% | 1% |

## Method and interpretation

Targeted H100 measurements, not a full sweep. Native cached Qwen state is split at a line boundary: the prefix remains on GPU and the tail is in mapped pinned host RAM. For R > 0, **both portions hold already-masked bytes**: masking is setup work, not challenge-time work. R=0 is the directly measured unmasked control. No codec or regeneration is used. Freed bytes use the harness's method-level state-buffer accounting: the separate honest reference allocation remains available for pairing. No secret workload or eviction is measured.

Before timing each point, three fresh nonces must match honest at the actual C and L, and a separate challenge must match NumPy. All CPU/GPU masked bytes are compared. Every timed attack is paired with honest on the same GPU and nonce, alternating order, using the existing 20 ms honest rewarm policy. Raw samples are saved. Layouts 1 and 4 are tested; latency also tests layout 32.

The zero-share split-reader row is a control, not an attack that frees memory. If it already misses the raw-reader deadline, a small positive share missing that deadline does not isolate the PCIe penalty: it also includes split-reader/compiler overhead. This experiment measures the existing implementation, not a lower bound on partial offload.

**Deadline:** D = the smallest all-GPU p99 among the tested layouts on this same GPU, including the zero-host-share split-reader control if it is faster, plus the explicitly labelled compute slack. Every candidate baseline has at least 100 samples, meeting the harness's p99 sample-count policy; actual counts are saved. The table uses attack p95 ≤ D (the existing partial-budget convention), not attack p5 or an assertion that every response passes. Slack 0.05 and 0.5 ms illustrate extra tolerance, including RTT uncertainty; no network latency was measured. A positive result is an observed attack budget, not a security upper bound. A failed tested layout/share does not rule out better attacks.

**Do not read this as “above X%, spot checks always catch it.”** A percentile crossing does not establish a deterministic detection boundary. The response-count column shows observed deadline acceptance, including occasional misses; finite samples cannot prove that every future challenge will pass or fail. Masking also does not itself add online cost to an attacker who stores already-masked host bytes.

The fastest attack layout is selected separately at each measured share by p95; all layout records remain in the JSON. Shares are percentages of the entire state, rounded to whole 64-byte lines. No sub-1% interpolation is used.

Paired Δ is the median per-nonce attack-minus-honest difference, using the fastest standalone raw-reader layout selected before the share scan. It diagnoses timing drift but does not replace the common deadline D.

Runs are reported separately: each uses its own same-GPU baselines. The repeat checks the zero-share control and the two key positive shares with more samples; it is not pooled with the first run or selected as a replacement for less favourable measurements.

## Per-point results

| run | state | R | regime | C | L | host share | best layout | n | honest D, ms | attack p95, ms | paired Δ, ms | ≤ D | ≤ D+0.05 ms | ≤ D+0.5 ms | responses ≤ D |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|---|---:|
| run 1 | kv | 0 | bandwidth | 270336 | 256 | 0% | 4 | 100 | 2.607025 | 2.595117 | +0.007552 | yes | yes | yes | 97/100 |
| run 1 | kv | 0 | bandwidth | 270336 | 256 | 0.01% | 4 | 100 | 2.607025 | 2.584803 | +0.007372 | yes | yes | yes | 98/100 |
| run 1 | kv | 0 | bandwidth | 270336 | 256 | 0.025% | 4 | 100 | 2.607025 | 2.581804 | +0.006641 | yes | yes | yes | 98/100 |
| run 1 | kv | 0 | bandwidth | 270336 | 256 | 0.05% | 4 | 100 | 2.607025 | 2.606984 | +0.007600 | yes | yes | yes | 95/100 |
| run 1 | kv | 0 | bandwidth | 270336 | 256 | 0.1% | 4 | 100 | 2.607025 | 2.601327 | +0.006155 | yes | yes | yes | 97/100 |
| run 1 | kv | 0 | bandwidth | 270336 | 256 | 0.25% | 4 | 100 | 2.607025 | 2.595968 | +0.003611 | yes | yes | yes | 97/100 |
| run 1 | kv | 0 | bandwidth | 270336 | 256 | 0.5% | 4 | 100 | 2.607025 | 2.586771 | -0.000684 | yes | yes | yes | 97/100 |
| run 1 | kv | 0 | bandwidth | 270336 | 256 | 1% | 4 | 100 | 2.607025 | 2.569696 | -0.010370 | yes | yes | yes | 98/100 |
| run 1 | kv | 0 | latency | 8448 | 256 | 0% | 4 | 100 | 0.228807 | 0.235807 | +0.004951 | no | yes | yes | 31/100 |
| run 1 | kv | 0 | latency | 8448 | 256 | 0.01% | 4 | 100 | 0.228807 | 0.237741 | +0.007099 | no | yes | yes | 14/100 |
| run 1 | kv | 0 | latency | 8448 | 256 | 0.025% | 4 | 100 | 0.228807 | 0.239478 | +0.008380 | no | yes | yes | 7/100 |
| run 1 | kv | 0 | latency | 8448 | 256 | 0.05% | 4 | 100 | 0.228807 | 0.236697 | +0.009353 | no | yes | yes | 7/100 |
| run 1 | kv | 0 | latency | 8448 | 256 | 0.1% | 4 | 100 | 0.228807 | 0.241472 | +0.010078 | no | yes | yes | 0/100 |
| run 1 | kv | 0 | latency | 8448 | 256 | 0.25% | 4 | 100 | 0.228807 | 0.241282 | +0.011697 | no | yes | yes | 0/100 |
| run 1 | kv | 0 | latency | 8448 | 256 | 0.5% | 4 | 100 | 0.228807 | 0.246757 | +0.018537 | no | yes | yes | 0/100 |
| run 1 | kv | 0 | latency | 8448 | 256 | 1% | 4 | 100 | 0.228807 | 0.256732 | +0.026468 | no | yes | yes | 0/100 |
| run 1 | kv | 1 | bandwidth | 270336 | 256 | 0% | 4 | 100 | 2.603471 | 2.604250 | +0.005643 | no | yes | yes | 93/100 |
| run 1 | kv | 1 | bandwidth | 270336 | 256 | 0.01% | 4 | 100 | 2.603471 | 2.600925 | +0.007079 | yes | yes | yes | 96/100 |
| run 1 | kv | 1 | bandwidth | 270336 | 256 | 0.025% | 4 | 100 | 2.603471 | 2.630270 | +0.007632 | no | yes | yes | 94/100 |
| run 1 | kv | 1 | bandwidth | 270336 | 256 | 0.05% | 4 | 100 | 2.603471 | 2.636821 | +0.008143 | no | yes | yes | 93/100 |
| run 1 | kv | 1 | bandwidth | 270336 | 256 | 0.1% | 4 | 100 | 2.603471 | 2.590188 | +0.006769 | yes | yes | yes | 97/100 |
| run 1 | kv | 1 | bandwidth | 270336 | 256 | 0.25% | 4 | 100 | 2.603471 | 2.635925 | +0.003414 | no | yes | yes | 91/100 |
| run 1 | kv | 1 | bandwidth | 270336 | 256 | 0.5% | 4 | 100 | 2.603471 | 2.601564 | -0.000035 | yes | yes | yes | 95/100 |
| run 1 | kv | 1 | bandwidth | 270336 | 256 | 1% | 4 | 100 | 2.603471 | 2.617527 | -0.007375 | no | yes | yes | 94/100 |
| run 2 | kv | 1 | bandwidth | 270336 | 256 | 0% | 4 | 200 | 2.631838 | 2.620515 | +0.008438 | yes | yes | yes | 193/200 |
| run 2 | kv | 1 | bandwidth | 270336 | 256 | 0.1% | 4 | 200 | 2.631838 | 2.611692 | +0.005873 | yes | yes | yes | 196/200 |
| run 2 | kv | 1 | bandwidth | 270336 | 256 | 1% | 4 | 200 | 2.631838 | 2.599312 | -0.006587 | yes | yes | yes | 194/200 |
| run 1 | kv | 1 | latency | 8448 | 256 | 0% | 4 | 100 | 0.230845 | 0.236980 | +0.006197 | no | yes | yes | 44/100 |
| run 1 | kv | 1 | latency | 8448 | 256 | 0.01% | 4 | 100 | 0.230845 | 0.237246 | +0.008037 | no | yes | yes | 33/100 |
| run 1 | kv | 1 | latency | 8448 | 256 | 0.025% | 4 | 100 | 0.230845 | 0.237062 | +0.009016 | no | yes | yes | 28/100 |
| run 1 | kv | 1 | latency | 8448 | 256 | 0.05% | 4 | 100 | 0.230845 | 0.238123 | +0.010092 | no | yes | yes | 24/100 |
| run 1 | kv | 1 | latency | 8448 | 256 | 0.1% | 4 | 100 | 0.230845 | 0.238896 | +0.010141 | no | yes | yes | 4/100 |
| run 1 | kv | 1 | latency | 8448 | 256 | 0.25% | 4 | 100 | 0.230845 | 0.243143 | +0.011567 | no | yes | yes | 0/100 |
| run 1 | kv | 1 | latency | 8448 | 256 | 0.5% | 4 | 100 | 0.230845 | 0.247254 | +0.017246 | no | yes | yes | 0/100 |
| run 1 | kv | 1 | latency | 8448 | 256 | 1% | 4 | 100 | 0.230845 | 0.259619 | +0.027459 | no | yes | yes | 0/100 |
| run 2 | kv | 1 | latency | 8448 | 256 | 0% | 4 | 200 | 0.236910 | 0.240628 | +0.006185 | no | yes | yes | 149/200 |
| run 2 | kv | 1 | latency | 8448 | 256 | 0.1% | 4 | 200 | 0.236910 | 0.243032 | +0.010863 | no | yes | yes | 40/200 |
| run 2 | kv | 1 | latency | 8448 | 256 | 1% | 4 | 200 | 0.236910 | 0.264872 | +0.029276 | no | yes | yes | 0/200 |
| run 1 | kv | 4 | bandwidth | 270336 | 256 | 0% | 4 | 100 | 2.733095 | 2.608575 | +0.008674 | yes | yes | yes | 99/100 |
| run 1 | kv | 4 | bandwidth | 270336 | 256 | 0.01% | 4 | 100 | 2.733095 | 2.630002 | +0.007095 | yes | yes | yes | 98/100 |
| run 1 | kv | 4 | bandwidth | 270336 | 256 | 0.025% | 4 | 100 | 2.733095 | 2.660525 | +0.007023 | yes | yes | yes | 96/100 |
| run 1 | kv | 4 | bandwidth | 270336 | 256 | 0.05% | 4 | 100 | 2.733095 | 2.709233 | +0.006569 | yes | yes | yes | 97/100 |
| run 1 | kv | 4 | bandwidth | 270336 | 256 | 0.1% | 4 | 100 | 2.733095 | 2.627373 | +0.005214 | yes | yes | yes | 96/100 |
| run 1 | kv | 4 | bandwidth | 270336 | 256 | 0.25% | 4 | 100 | 2.733095 | 2.623770 | +0.005006 | yes | yes | yes | 98/100 |
| run 1 | kv | 4 | bandwidth | 270336 | 256 | 0.5% | 4 | 100 | 2.733095 | 2.675429 | +0.001050 | yes | yes | yes | 95/100 |
| run 1 | kv | 4 | bandwidth | 270336 | 256 | 1% | 4 | 100 | 2.733095 | 2.633852 | -0.007596 | yes | yes | yes | 98/100 |
| run 1 | kv | 4 | latency | 8448 | 256 | 0% | 4 | 100 | 0.230386 | 0.235242 | +0.005087 | no | yes | yes | 60/100 |
| run 1 | kv | 4 | latency | 8448 | 256 | 0.01% | 4 | 100 | 0.230386 | 0.235939 | +0.008580 | no | yes | yes | 36/100 |
| run 1 | kv | 4 | latency | 8448 | 256 | 0.025% | 4 | 100 | 0.230386 | 0.237092 | +0.008077 | no | yes | yes | 30/100 |
| run 1 | kv | 4 | latency | 8448 | 256 | 0.05% | 4 | 100 | 0.230386 | 0.243820 | +0.010984 | no | yes | yes | 3/100 |
| run 1 | kv | 4 | latency | 8448 | 256 | 0.1% | 4 | 100 | 0.230386 | 0.240963 | +0.011132 | no | yes | yes | 4/100 |
| run 1 | kv | 4 | latency | 8448 | 256 | 0.25% | 4 | 100 | 0.230386 | 0.240271 | +0.011286 | no | yes | yes | 0/100 |
| run 1 | kv | 4 | latency | 8448 | 256 | 0.5% | 4 | 100 | 0.230386 | 0.247178 | +0.018422 | no | yes | yes | 0/100 |
| run 1 | kv | 4 | latency | 8448 | 256 | 1% | 4 | 100 | 0.230386 | 0.259094 | +0.028147 | no | yes | yes | 0/100 |
| run 1 | weights | 0 | bandwidth | 270336 | 256 | 0% | 4 | 100 | 2.646938 | 2.609650 | +0.008657 | yes | yes | yes | 98/100 |
| run 1 | weights | 0 | bandwidth | 270336 | 256 | 0.01% | 4 | 100 | 2.646938 | 2.597962 | +0.006083 | yes | yes | yes | 100/100 |
| run 1 | weights | 0 | bandwidth | 270336 | 256 | 0.025% | 4 | 100 | 2.646938 | 2.602626 | +0.007080 | yes | yes | yes | 98/100 |
| run 1 | weights | 0 | bandwidth | 270336 | 256 | 0.05% | 4 | 100 | 2.646938 | 2.604866 | +0.005350 | yes | yes | yes | 98/100 |
| run 1 | weights | 0 | bandwidth | 270336 | 256 | 0.1% | 4 | 100 | 2.646938 | 2.604589 | +0.006704 | yes | yes | yes | 100/100 |
| run 1 | weights | 0 | bandwidth | 270336 | 256 | 0.25% | 4 | 100 | 2.646938 | 2.601049 | +0.003693 | yes | yes | yes | 99/100 |
| run 1 | weights | 0 | bandwidth | 270336 | 256 | 0.5% | 4 | 100 | 2.646938 | 2.592557 | -0.001189 | yes | yes | yes | 100/100 |
| run 1 | weights | 0 | bandwidth | 270336 | 256 | 1% | 4 | 100 | 2.646938 | 2.599193 | -0.008652 | yes | yes | yes | 98/100 |
| run 1 | weights | 0 | latency | 8448 | 256 | 0% | 4 | 100 | 0.229150 | 0.235282 | +0.004647 | no | yes | yes | 51/100 |
| run 1 | weights | 0 | latency | 8448 | 256 | 0.01% | 4 | 100 | 0.229150 | 0.236236 | +0.007217 | no | yes | yes | 26/100 |
| run 1 | weights | 0 | latency | 8448 | 256 | 0.025% | 4 | 100 | 0.229150 | 0.236057 | +0.008427 | no | yes | yes | 27/100 |
| run 1 | weights | 0 | latency | 8448 | 256 | 0.05% | 4 | 100 | 0.229150 | 0.235849 | +0.008971 | no | yes | yes | 18/100 |
| run 1 | weights | 0 | latency | 8448 | 256 | 0.1% | 4 | 100 | 0.229150 | 0.237596 | +0.010581 | no | yes | yes | 3/100 |
| run 1 | weights | 0 | latency | 8448 | 256 | 0.25% | 4 | 100 | 0.229150 | 0.239888 | +0.010998 | no | yes | yes | 0/100 |
| run 1 | weights | 0 | latency | 8448 | 256 | 0.5% | 4 | 100 | 0.229150 | 0.248351 | +0.018503 | no | yes | yes | 0/100 |
| run 1 | weights | 0 | latency | 8448 | 256 | 1% | 4 | 100 | 0.229150 | 0.257430 | +0.027768 | no | yes | yes | 0/100 |
| run 1 | weights | 1 | bandwidth | 270336 | 256 | 0% | 4 | 100 | 2.678984 | 2.624889 | +0.009651 | yes | yes | yes | 97/100 |
| run 1 | weights | 1 | bandwidth | 270336 | 256 | 0.01% | 4 | 100 | 2.678984 | 2.607535 | +0.008022 | yes | yes | yes | 98/100 |
| run 1 | weights | 1 | bandwidth | 270336 | 256 | 0.025% | 4 | 100 | 2.678984 | 2.612671 | +0.008114 | yes | yes | yes | 98/100 |
| run 1 | weights | 1 | bandwidth | 270336 | 256 | 0.05% | 4 | 100 | 2.678984 | 2.615601 | +0.007950 | yes | yes | yes | 97/100 |
| run 1 | weights | 1 | bandwidth | 270336 | 256 | 0.1% | 4 | 100 | 2.678984 | 2.605771 | +0.007493 | yes | yes | yes | 99/100 |
| run 1 | weights | 1 | bandwidth | 270336 | 256 | 0.25% | 4 | 100 | 2.678984 | 2.629365 | +0.003906 | yes | yes | yes | 98/100 |
| run 1 | weights | 1 | bandwidth | 270336 | 256 | 0.5% | 4 | 100 | 2.678984 | 2.612655 | -0.000026 | yes | yes | yes | 97/100 |
| run 1 | weights | 1 | bandwidth | 270336 | 256 | 1% | 4 | 100 | 2.678984 | 2.603103 | -0.008752 | yes | yes | yes | 98/100 |
| run 2 | weights | 1 | bandwidth | 270336 | 256 | 0% | 4 | 200 | 2.654822 | 2.622858 | +0.008544 | yes | yes | yes | 198/200 |
| run 2 | weights | 1 | bandwidth | 270336 | 256 | 0.1% | 4 | 200 | 2.654822 | 2.641827 | +0.005756 | yes | yes | yes | 193/200 |
| run 2 | weights | 1 | bandwidth | 270336 | 256 | 1% | 4 | 200 | 2.654822 | 2.610493 | -0.006430 | yes | yes | yes | 196/200 |
| run 1 | weights | 1 | latency | 8448 | 256 | 0% | 4 | 100 | 0.228664 | 0.235938 | +0.004331 | no | yes | yes | 29/100 |
| run 1 | weights | 1 | latency | 8448 | 256 | 0.01% | 4 | 100 | 0.228664 | 0.235940 | +0.008929 | no | yes | yes | 12/100 |
| run 1 | weights | 1 | latency | 8448 | 256 | 0.025% | 4 | 100 | 0.228664 | 0.239367 | +0.010110 | no | yes | yes | 5/100 |
| run 1 | weights | 1 | latency | 8448 | 256 | 0.05% | 4 | 100 | 0.228664 | 0.237899 | +0.010477 | no | yes | yes | 1/100 |
| run 1 | weights | 1 | latency | 8448 | 256 | 0.1% | 4 | 100 | 0.228664 | 0.239149 | +0.010464 | no | yes | yes | 0/100 |
| run 1 | weights | 1 | latency | 8448 | 256 | 0.25% | 4 | 100 | 0.228664 | 0.239837 | +0.010991 | no | yes | yes | 0/100 |
| run 1 | weights | 1 | latency | 8448 | 256 | 0.5% | 4 | 100 | 0.228664 | 0.250430 | +0.018493 | no | yes | yes | 0/100 |
| run 1 | weights | 1 | latency | 8448 | 256 | 1% | 4 | 100 | 0.228664 | 0.258436 | +0.028187 | no | yes | yes | 0/100 |
| run 2 | weights | 1 | latency | 8448 | 256 | 0% | 4 | 200 | 0.241933 | 0.245834 | +0.006289 | no | yes | yes | 182/200 |
| run 2 | weights | 1 | latency | 8448 | 256 | 0.1% | 4 | 200 | 0.241933 | 0.243444 | +0.010394 | no | yes | yes | 185/200 |
| run 2 | weights | 1 | latency | 8448 | 256 | 1% | 4 | 200 | 0.241933 | 0.263837 | +0.028947 | no | yes | yes | 0/200 |
| run 1 | weights | 4 | bandwidth | 270336 | 256 | 0% | 4 | 100 | 2.639065 | 2.620283 | +0.010767 | yes | yes | yes | 96/100 |
| run 1 | weights | 4 | bandwidth | 270336 | 256 | 0.01% | 4 | 100 | 2.639065 | 2.639380 | +0.007796 | no | yes | yes | 94/100 |
| run 1 | weights | 4 | bandwidth | 270336 | 256 | 0.025% | 4 | 100 | 2.639065 | 2.657334 | +0.007432 | no | yes | yes | 94/100 |
| run 1 | weights | 4 | bandwidth | 270336 | 256 | 0.05% | 4 | 100 | 2.639065 | 2.609167 | +0.007799 | yes | yes | yes | 96/100 |
| run 1 | weights | 4 | bandwidth | 270336 | 256 | 0.1% | 4 | 100 | 2.639065 | 2.608540 | +0.006161 | yes | yes | yes | 96/100 |
| run 1 | weights | 4 | bandwidth | 270336 | 256 | 0.25% | 4 | 100 | 2.639065 | 2.748921 | +0.004246 | no | no | yes | 85/100 |
| run 1 | weights | 4 | bandwidth | 270336 | 256 | 0.5% | 4 | 100 | 2.639065 | 2.702593 | +0.004639 | no | no | yes | 91/100 |
| run 1 | weights | 4 | bandwidth | 270336 | 256 | 1% | 4 | 100 | 2.639065 | 2.603168 | -0.007962 | yes | yes | yes | 96/100 |
| run 1 | weights | 4 | latency | 8448 | 256 | 0% | 4 | 100 | 0.229982 | 0.236215 | +0.006604 | no | yes | yes | 45/100 |
| run 1 | weights | 4 | latency | 8448 | 256 | 0.01% | 4 | 100 | 0.229982 | 0.237886 | +0.009371 | no | yes | yes | 11/100 |
| run 1 | weights | 4 | latency | 8448 | 256 | 0.025% | 4 | 100 | 0.229982 | 0.238176 | +0.009205 | no | yes | yes | 27/100 |
| run 1 | weights | 4 | latency | 8448 | 256 | 0.05% | 4 | 100 | 0.229982 | 0.236923 | +0.009571 | no | yes | yes | 16/100 |
| run 1 | weights | 4 | latency | 8448 | 256 | 0.1% | 4 | 100 | 0.229982 | 0.238708 | +0.010158 | no | yes | yes | 5/100 |
| run 1 | weights | 4 | latency | 8448 | 256 | 0.25% | 4 | 100 | 0.229982 | 0.242226 | +0.011814 | no | yes | yes | 0/100 |
| run 1 | weights | 4 | latency | 8448 | 256 | 0.5% | 4 | 100 | 0.229982 | 0.251091 | +0.019116 | no | yes | yes | 0/100 |
| run 1 | weights | 4 | latency | 8448 | 256 | 1% | 4 | 100 | 0.229982 | 0.258648 | +0.027955 | no | yes | yes | 0/100 |

## Provenance and reproduction

- `20261205_H100_masked-partial-small-shares`: NVIDIA H100 80GB HBM3; GPU UUIDs `GPU-602cc294-1714-e931-9910-485ea5d52270, GPU-833340d9-4fb7-fe03-e4d3-6a1a09ca36cd`; code `cd5cb6b52227f2661294447af053392598934cbb`; quick=False.
  - kv: 4227858432 bytes; source SHA-256 `aa862ce80ad0efe661fb05114e6b28c516c23903cfc28ef79a386ef8220e5e72`; cache=hit.
  - weights: 15231233024 bytes; source SHA-256 `48f0666d83ccf99bc7da55c6b4b520c7ece8f72f9dc3fede511ba329ac368228`; cache=hit.
- `20261205_H100_masked-partial-repeat`: NVIDIA H100 80GB HBM3; GPU UUIDs `GPU-5f80a743-c88b-fa09-9a7e-010eed81c17f, GPU-dd28a314-4590-dd56-11e5-c86206c2c2dd`; code `3de1e459f747a148bd3d9ecc9a1b26f63303b4bb`; quick=False.
  - kv: 4227858432 bytes; source SHA-256 `aa862ce80ad0efe661fb05114e6b28c516c23903cfc28ef79a386ef8220e5e72`; cache=hit.
  - weights: 15231233024 bytes; source SHA-256 `48f0666d83ccf99bc7da55c6b4b520c7ece8f72f9dc3fede511ba329ac368228`; cache=hit.

Runner: `modal run --detach modal_app.py::masked_partial --args '--shares <comma-separated fractions> --mask-rounds <rounds> --runs 100 --honest-runs 200'` (run in the shell background; H100, 196608 MiB host memory, 16 CPUs). The function has a 15-minute ceiling and the child process a 14-minute ceiling.

Regenerate and audit this report with `python -m scripts.report_masked_partial <result files> --out docs/masked-partial-report.md`. `results/latest.json` and README headline blocks are not modified. No T4 extrapolation, certified acceptance probability, or bound against untested attacks is claimed.
