# Masked partial offload at small shares

**Read this first.** The earlier runs below measured KV and weights on different single GPUs, so their crossings mix up the state with the machine. An independent review found that the host-path speed, and with it the crossing, differs between H100 machines, and that a burst of host-side interference inflated the KV R=0 rows of the dense bandwidth run. The section below supersedes the single-GPU estimates: it measures the same grid on separate GPUs, with KV and weights on one GPU each, shuffled share order, and no smoothing. In the older sections, the D+0 rows carry no information, because the zero-share control already misses that deadline in several cases.

Generated analysis: `results/analysis/20261205_masked-partial-replicates.json` (SHA-256 `ee3c064642e314dc19aa796237090a24ad22f34f07284426c0062b2a98a0b261`).

### Offload limit across separate GPUs

Containers: 24 result files from 10 GPUs. Each GPU measured KV and weights itself, with its own honest baseline D (best honest p99). Shares ran in shuffled order. A share passes when the cheater's p95 is at or below D + slack. The crossing is the largest share a cheater can use: it interpolates between the last passing share and the next one, on raw points. Nothing is pooled across GPUs.

#### Headline

- **B200**, 2 GPUs, every state, regime and R: D+0.05 ms: 0.40% to 9.31% (1 of 16 cases fail even with nothing offloaded); D+0.5 ms: 1.83% to 8.50% (4 of 16 cases pass the whole grid).
- **H100**, 6 GPUs, every state, regime and R: D+0.05 ms: 0.80% to 3.17%; D+0.5 ms: 1.09% to 8.34% (12 of 64 cases pass the whole grid).
- **H200**, 2 GPUs, every state, regime and R: D+0.05 ms: 1.05% to 2.57%; D+0.5 ms: 2.29% to 4.82% (4 of 16 cases pass the whole grid).

#### Spread of the crossing (p95 criterion)

| GPU | state | regime | R | deadline | containers | min | median | max | noisy |
|---|---|---|---:|---|---:|---:|---:|---:|---:|
| B200 | kv | bandwidth | 0 | D+0.05 ms | 1/2 (1 below grid, 0 above grid) | 0.60% | 0.60% | 0.60% | 1 |
| B200 | kv | bandwidth | 0 | D+0.5 ms | 2/2 | 2.13% | 2.15% | 2.16% | 0 |
| B200 | kv | bandwidth | 1 | D+0.05 ms | 2/2 | 0.40% | 0.52% | 0.64% | 2 |
| B200 | kv | bandwidth | 1 | D+0.5 ms | 2/2 | 2.07% | 2.16% | 2.26% | 0 |
| B200 | kv | latency | 0 | D+0.05 ms | 2/2 | 1.99% | 5.65% | 9.31% | 0 |
| B200 | kv | latency | 0 | D+0.5 ms | 0/2 (0 below grid, 2 above grid) | — | — | — | 0 |
| B200 | kv | latency | 1 | D+0.05 ms | 2/2 | 1.63% | 1.94% | 2.24% | 0 |
| B200 | kv | latency | 1 | D+0.5 ms | 0/2 (0 below grid, 2 above grid) | — | — | — | 0 |
| B200 | weights | bandwidth | 0 | D+0.05 ms | 2/2 | 1.17% | 1.34% | 1.50% | 0 |
| B200 | weights | bandwidth | 0 | D+0.5 ms | 2/2 | 1.83% | 1.91% | 1.99% | 0 |
| B200 | weights | bandwidth | 1 | D+0.05 ms | 2/2 | 1.52% | 1.58% | 1.65% | 1 |
| B200 | weights | bandwidth | 1 | D+0.5 ms | 2/2 | 1.91% | 2.01% | 2.11% | 1 |
| B200 | weights | latency | 0 | D+0.05 ms | 2/2 | 1.59% | 1.78% | 1.97% | 0 |
| B200 | weights | latency | 0 | D+0.5 ms | 2/2 | 8.38% | 8.44% | 8.50% | 0 |
| B200 | weights | latency | 1 | D+0.05 ms | 2/2 | 1.82% | 1.96% | 2.11% | 1 |
| B200 | weights | latency | 1 | D+0.5 ms | 2/2 | 8.46% | 8.47% | 8.48% | 0 |
| H100 | kv | bandwidth | 0 | D+0.05 ms | 8/8 | 0.88% | 2.38% | 2.58% | 2 |
| H100 | kv | bandwidth | 0 | D+0.5 ms | 8/8 | 1.15% | 2.84% | 3.04% | 1 |
| H100 | kv | bandwidth | 1 | D+0.05 ms | 8/8 | 1.00% | 2.38% | 2.54% | 0 |
| H100 | kv | bandwidth | 1 | D+0.5 ms | 8/8 | 1.12% | 2.84% | 2.96% | 0 |
| H100 | kv | latency | 0 | D+0.05 ms | 8/8 | 1.88% | 2.24% | 3.17% | 0 |
| H100 | kv | latency | 0 | D+0.5 ms | 2/8 (0 below grid, 6 above grid) | 7.35% | 7.69% | 8.04% | 0 |
| H100 | kv | latency | 1 | D+0.05 ms | 8/8 | 2.12% | 2.35% | 3.02% | 0 |
| H100 | kv | latency | 1 | D+0.5 ms | 2/8 (0 below grid, 6 above grid) | 7.21% | 7.78% | 8.34% | 0 |
| H100 | weights | bandwidth | 0 | D+0.05 ms | 8/8 | 0.80% | 2.09% | 2.59% | 0 |
| H100 | weights | bandwidth | 0 | D+0.5 ms | 8/8 | 1.09% | 2.52% | 3.02% | 0 |
| H100 | weights | bandwidth | 1 | D+0.05 ms | 8/8 | 0.93% | 2.11% | 2.72% | 0 |
| H100 | weights | bandwidth | 1 | D+0.5 ms | 8/8 | 1.12% | 2.46% | 3.03% | 0 |
| H100 | weights | latency | 0 | D+0.05 ms | 8/8 | 1.70% | 1.93% | 2.20% | 0 |
| H100 | weights | latency | 0 | D+0.5 ms | 8/8 | 4.64% | 4.71% | 4.75% | 0 |
| H100 | weights | latency | 1 | D+0.05 ms | 8/8 | 1.68% | 1.94% | 2.18% | 1 |
| H100 | weights | latency | 1 | D+0.5 ms | 8/8 | 4.67% | 4.69% | 4.72% | 0 |
| H200 | kv | bandwidth | 0 | D+0.05 ms | 2/2 | 2.27% | 2.31% | 2.34% | 1 |
| H200 | kv | bandwidth | 0 | D+0.5 ms | 2/2 | 2.57% | 2.64% | 2.71% | 0 |
| H200 | kv | bandwidth | 1 | D+0.05 ms | 2/2 | 2.28% | 2.42% | 2.57% | 0 |
| H200 | kv | bandwidth | 1 | D+0.5 ms | 2/2 | 2.64% | 2.71% | 2.79% | 0 |
| H200 | kv | latency | 0 | D+0.05 ms | 2/2 | 1.77% | 1.90% | 2.03% | 1 |
| H200 | kv | latency | 0 | D+0.5 ms | 0/2 (0 below grid, 2 above grid) | — | — | — | 0 |
| H200 | kv | latency | 1 | D+0.05 ms | 2/2 | 1.05% | 1.47% | 1.89% | 0 |
| H200 | kv | latency | 1 | D+0.5 ms | 0/2 (0 below grid, 2 above grid) | — | — | — | 0 |
| H200 | weights | bandwidth | 0 | D+0.05 ms | 2/2 | 1.93% | 2.12% | 2.30% | 0 |
| H200 | weights | bandwidth | 0 | D+0.5 ms | 2/2 | 2.29% | 2.47% | 2.65% | 0 |
| H200 | weights | bandwidth | 1 | D+0.05 ms | 2/2 | 1.89% | 1.96% | 2.03% | 0 |
| H200 | weights | bandwidth | 1 | D+0.5 ms | 2/2 | 2.34% | 2.35% | 2.36% | 0 |
| H200 | weights | latency | 0 | D+0.05 ms | 2/2 | 1.40% | 1.55% | 1.70% | 0 |
| H200 | weights | latency | 0 | D+0.5 ms | 2/2 | 4.72% | 4.74% | 4.76% | 0 |
| H200 | weights | latency | 1 | D+0.05 ms | 2/2 | 1.45% | 1.56% | 1.67% | 0 |
| H200 | weights | latency | 1 | D+0.5 ms | 2/2 | 4.77% | 4.79% | 4.82% | 0 |

“noisy” counts containers with at least one isolated failing share below the crossing (a p95 spike); containers counts result files, and a GPU that ran twice counts twice.

#### Same GPU, measured twice (bandwidth regime, R = 1, D+0.05 ms)

Modal reused some GPUs for later replicates, which tests repeatability on one machine.

| GPU | state | runs | crossings |
|---|---|---:|---|
| H100 24bd54b6 | kv | 2 | 2.38%, 2.38% |
| H100 24bd54b6 | weights | 2 | 2.12%, 2.06% |
| H100 2b9f1fa5 | kv | 2 | 2.48%, 2.33% |
| H100 2b9f1fa5 | weights | 2 | 2.10%, 2.15% |

#### Host-path speed and the knee (bandwidth regime, R = 1)

Model: response time stays flat while host reads hide behind GPU-memory reads, then rises in a straight line. A line through the host-bound points (shares up to 4%) gives the host-path speed (from its slope) and the fitted knee (where it meets the honest median). The fit uses the same timings as the crossing, so it describes each GPU's curve; it is not an independent prediction. Bulk H2D, a separate pinned-copy probe in the same container, does not separate the slow and fast machines. For KV the knee is close to host-path speed / effective HBM speed; for weights the line is steeper but starts later, so that simple ratio does not hold for weights.

| GPU | cloud | CPU | state | bulk H2D GB/s | host-path GB/s | effective HBM GB/s | fitted knee | measured crossing D+0.05 (p95) |
|---|---|---|---|---:|---:|---:|---:|---:|
| H100 0c51ee90 | CLOUD_PROVIDER_UNSPECIFIED | GenuineIntel 6/143 | kv | 55.3 | 18.7 | 1716 | 0.92% | 1.05% |
| H100 0c51ee90 | CLOUD_PROVIDER_UNSPECIFIED | GenuineIntel 6/143 | weights | 55.3 | 18.6 | 1706 | 0.95% | 1.03% |
| H100 24bd54b6 | CLOUD_PROVIDER_UNSPECIFIED | GenuineIntel 6/143 | kv | 52.9 | 32.6 | 1722 | 2.52% | 2.38% |
| H100 24bd54b6 | CLOUD_PROVIDER_UNSPECIFIED | GenuineIntel 6/143 | weights | 52.9 | 16.7 | 1712 | 2.46% | 2.12% |
| H100 2b9f1fa5 | CLOUD_PROVIDER_UNSPECIFIED | GenuineIntel 6/143 | kv | 52.9 | 32.5 | 1721 | 2.51% | 2.48% |
| H100 2b9f1fa5 | CLOUD_PROVIDER_UNSPECIFIED | GenuineIntel 6/143 | weights | 52.9 | 18.2 | 1709 | 2.44% | 2.10% |
| H100 b74aa732 | CLOUD_PROVIDER_UNSPECIFIED | GenuineIntel 6/143 | kv | 51.8 | 15.5 | 1721 | 1.04% | 1.00% |
| H100 b74aa732 | CLOUD_PROVIDER_UNSPECIFIED | GenuineIntel 6/143 | weights | 51.8 | 13.8 | 1710 | 1.01% | 0.93% |
| H100 dacda5b7 | CLOUD_PROVIDER_UNSPECIFIED | GenuineIntel 6/143 | kv | 55.3 | 43.0 | 1714 | 2.43% | 2.54% |
| H100 dacda5b7 | CLOUD_PROVIDER_UNSPECIFIED | GenuineIntel 6/143 | weights | 55.3 | 12.0 | 1705 | 2.72% | 2.72% |
| H100 300b9ce0 | CLOUD_PROVIDER_UNSPECIFIED | GenuineIntel 6/143 | kv | 55.4 | 42.8 | 1715 | 2.43% | 2.51% |
| H100 300b9ce0 | CLOUD_PROVIDER_UNSPECIFIED | GenuineIntel 6/143 | weights | 55.4 | 13.7 | 1708 | 2.81% | 2.50% |
| H100 24bd54b6 | CLOUD_PROVIDER_UNSPECIFIED | GenuineIntel 6/143 | kv | 26.5 | 32.7 | 1722 | 2.51% | 2.38% |
| H100 24bd54b6 | CLOUD_PROVIDER_UNSPECIFIED | GenuineIntel 6/143 | weights | 26.5 | 15.1 | 1712 | 2.51% | 2.06% |
| H100 2b9f1fa5 | CLOUD_PROVIDER_UNSPECIFIED | GenuineIntel 6/143 | kv | 55.1 | 32.4 | 1720 | 2.52% | 2.33% |
| H100 2b9f1fa5 | CLOUD_PROVIDER_UNSPECIFIED | GenuineIntel 6/143 | weights | 55.1 | 17.7 | 1710 | 2.42% | 2.15% |
| H200 35f92f9f | CLOUD_PROVIDER_AWS | GenuineIntel 6/143 | kv | 55.3 | 35.0 | 1942 | 1.95% | 2.28% |
| H200 35f92f9f | CLOUD_PROVIDER_AWS | GenuineIntel 6/143 | weights | 55.3 | 21.4 | 1938 | 1.92% | 1.89% |
| H200 aefa8f31 | CLOUD_PROVIDER_AWS | GenuineIntel 6/143 | kv | 55.3 | 28.9 | 1866 | 2.18% | 2.57% |
| H200 aefa8f31 | CLOUD_PROVIDER_AWS | GenuineIntel 6/143 | weights | 55.3 | 24.7 | 1902 | 1.83% | 2.03% |
| B200 0a7de849 | CLOUD_PROVIDER_AWS | GenuineIntel 6/207 | kv | 55.2 | 36.0 | 2210 | 1.80% | 0.40% |
| B200 0a7de849 | CLOUD_PROVIDER_AWS | GenuineIntel 6/207 | weights | 55.2 | 31.4 | 2177 | 1.57% | 1.52% |
| B200 46c127a6 | CLOUD_PROVIDER_AWS | GenuineIntel 6/207 | kv | 55.4 | 41.3 | 2197 | 1.74% | 0.64% |
| B200 46c127a6 | CLOUD_PROVIDER_AWS | GenuineIntel 6/207 | weights | 55.4 | 27.3 | 2163 | 1.73% | 1.65% |

#### Host-side interference

Points below the knee where at least 10% of cheater runs were more than 0.3 ms slower than their median while the honest runs interleaved with them on the same GPU stayed fast (at most 2% slow). These inflate p95 without a slower median.

| GPU | state | regime | R | share | slow cheater runs | slow honest runs | median | p95 |
|---|---|---|---:|---:|---:|---:|---:|---:|
| B200 0a7de849 | weights | bandwidth | 1 | 0.75% | 16% | 0% | 2.33 ms | 3.24 ms |

#### Slow honest tail

D is the honest p99, so a few slow honest runs loosen the deadline and give the cheater room. Cases where the honest p99 is more than 20% above the honest median:

| GPU | state | regime | R | honest median | honest p99 = D | crossing D+0.05 |
|---|---|---|---:|---:|---:|---:|
| H200 35f92f9f | kv | bandwidth | 0 | 2.175 ms | 2.701 ms | 2.27% |
| H200 35f92f9f | weights | bandwidth | 0 | 2.249 ms | 2.747 ms | 2.30% |
| H200 aefa8f31 | kv | bandwidth | 0 | 2.234 ms | 2.836 ms | 2.34% |
| H200 aefa8f31 | kv | bandwidth | 1 | 2.373 ms | 2.965 ms | 2.57% |
| H200 aefa8f31 | weights | bandwidth | 1 | 2.329 ms | 2.866 ms | 2.03% |
| B200 0a7de849 | kv | latency | 0 | 0.252 ms | 0.396 ms | 9.31% |

Regenerate it with `python -m neumann.masked_partial_replicates results/masked-partial-replicates/*/*/*.json --out results/analysis/20261205_masked-partial-replicates.json`.

# Earlier single-GPU runs

Result files:
- **run 1:** `results/20261205_H100_masked-partial-small-shares.json` (SHA-256 `cbeb8e0b9692df11805020d82c277a68ec8dd90dd63397a8c95650df5ac80a83`)
  - Immutable source `results/masked-partial/20261205T112243_H100_masked-partial/20261205T102252Z_h100_masked-partial_kv.json` (SHA-256 `8209fe7332706bb1ef66bb05c130050f4f4ec65711648d69d32430486739133e`)
  - Immutable source `results/masked-partial/20261205T112243_H100_masked-partial/20261205T102251Z_h100_masked-partial_weights.json` (SHA-256 `221d389dc907d6d1b11311113bdc97a150d685ea0cbbf6a09a02bee3bf2177db`)
- **run 2:** `results/20261205_H100_masked-partial-repeat.json` (SHA-256 `3bb7382cd33b8ad1e71a86e21283aea0c318531a5c01fdf261dcaf63b697dfd2`)
  - Immutable source `results/masked-partial/20261205T113023_H100_masked-partial/20261205T103033Z_h100_masked-partial_kv.json` (SHA-256 `55e08571093eea5783b4e3c8ca51fb638e2a7ce33075f7d96627855048915e2f`)
  - Immutable source `results/masked-partial/20261205T113023_H100_masked-partial/20261205T103033Z_h100_masked-partial_weights.json` (SHA-256 `49dac629d7021d66987dd2821c326715fca2cf3b2ee8886efab2d76956dcfcf1`)
- **run 3:** `results/20261205_H100_masked-partial-above-one-percent.json` (SHA-256 `9694427fabb14a387ca2bb13da95665211c9972b5f82b35ff0d3ebc9353eb62e`)
  - Immutable source `results/masked-partial/20261205T120317_H100_masked-partial/20261205T110326Z_h100_masked-partial_kv.json` (SHA-256 `5debea3ddaf7dcc0799486842d105549b0d0cd265c18320c6ecfd5b32ad1cdce`)
  - Immutable source `results/masked-partial/20261205T120317_H100_masked-partial/20261205T110327Z_h100_masked-partial_weights.json` (SHA-256 `a3d50afb84985ea13761bf64ef7ad1c0b840fef14076cdf2b030ca374facebe6`)
- **run 4:** `results/20261205_H100_masked-partial-dense-bandwidth.json` (SHA-256 `050f567503b74ca7807899e5ff187aa9d6f4bdfe2e024e9025a58e24c2372126`)
  - Immutable source `results/masked-partial/20261205T121827_H100_masked-partial/20261205T111837Z_h100_masked-partial_kv.json` (SHA-256 `b3b2c2aad37c41b178af2611d89f1bfb6d4a9f6aa2a8640054693e7cb54a0714`)
  - Immutable source `results/masked-partial/20261205T121827_H100_masked-partial/20261205T111839Z_h100_masked-partial_weights.json` (SHA-256 `35b951f4382dbf1f11cbad92a21a9607ddf7e34e3e25d66d61d3b7c18b559cef`)
- **run 5:** `results/20261205_H100_masked-partial-dense-latency.json` (SHA-256 `5558e3bc73d7f2ae51d08ba297c7b1c6ec0ab6f2feac267d40f98bcb218020b6`)
  - Immutable source `results/masked-partial/20261205T121828_H100_masked-partial/20261205T111839Z_h100_masked-partial_kv.json` (SHA-256 `063e064f9317f07ea6c32ddf30d7cf5e061df3a806b5e02e367a757706f4b549`)
  - Immutable source `results/masked-partial/20261205T121828_H100_masked-partial/20261205T111839Z_h100_masked-partial_weights.json` (SHA-256 `ff62b6623d72fbe4e8bd1643c520db7b89a103cd477ecae6baf52b5255c451b5`)

## Dense-grid limit estimates with bootstrap uncertainty

Generated analysis: `results/analysis/20261205_H100_masked-partial-limits.json` (SHA-256 `2ab83b4a28a0b1867d0b6c1ecf585b12213d112124442eb4b37ab6dfc878142f`).

**s\* is a model-based crossing estimate, not an exactly known physical limit.** Dense bandwidth and latency runs are fitted separately, using only each run's own GPU and baseline; no earlier run is pooled into the fit. The crossing concerns the tested reader/layout envelope, not an upper bound against better attacks.

Method: equal-weight isotonic LS + adjacent-knot linear interpolation. Equal-weight pool-adjacent-violators regression projects the measurements onto a non-decreasing curve; this is a model adjustment, not a change to the raw data. The crossing is linearly interpolated only between adjacent fitted knots at measured shares. There is no global straight-line fit across the bandwidth knee, and no extrapolation beyond the measured grid.

Bootstrap: 1000 replicates, seed 20261205. Independently resample the saved responses within every layout/share and honest record, reselect the best layout's p95 at every share, recompute D as the minimum all-GPU p99, refit, and recross each deadline. A zero-share control's same bootstrap draw supplies its p95 and baseline p99. Intervals are the 2.5th/97.5th empirical inverse-CDF percentiles, retaining left/right-censored order statistics rather than discarding them or interpolating infinities. These are conditional sampling intervals, not uncertainty over hardware, thermal drift, model choice, or serial correlation.

| case | deadline | s* | bootstrap 95% CI | measured knot bracket | method |
|---|---|---:|---|---|---|
| kv, bandwidth, R=0 | D+0 ms | 0.085% | 0.009% to 0.506% | 0%–0.5% | isotonic + local linear |
| kv, bandwidth, R=0 | D+0.05 ms | 0.363% | 0.099% to 0.514% | 0%–0.5% | isotonic + local linear |
| kv, bandwidth, R=0 | D+0.5 ms | 0.572% | 0.543% to 0.589% | 0.5%–0.75% | isotonic + local linear |
| kv, bandwidth, R=1 | D+0 ms | 1.038% | 0.108% to 1.063% | 1%–1.25% | isotonic + local linear |
| kv, bandwidth, R=1 | D+0.05 ms | 1.057% | 0.902% to 1.081% | 1%–1.25% | isotonic + local linear |
| kv, bandwidth, R=1 | D+0.5 ms | 1.227% | 1.170% to 1.249% | 1%–1.25% | isotonic + local linear |
| weights, bandwidth, R=0 | D+0 ms | 0.501% | below 0% (zero-share misses) to 0.505% | 0.5%–0.75% | isotonic + local linear |
| weights, bandwidth, R=0 | D+0.05 ms | 0.533% | 0.514% to 0.537% | 0.5%–0.75% | isotonic + local linear |
| weights, bandwidth, R=0 | D+0.5 ms | 0.780% | 0.690% to 0.785% | 0.75%–1% | isotonic + local linear |
| weights, bandwidth, R=1 | D+0 ms | 0.584% | below 0% (zero-share misses) to 0.614% | 0.5%–0.75% | isotonic + local linear |
| weights, bandwidth, R=1 | D+0.05 ms | 0.629% | below 0% (zero-share misses) to 0.652% | 0.5%–0.75% | isotonic + local linear |
| weights, bandwidth, R=1 | D+0.5 ms | 0.834% | 0.790% to 0.837% | 0.75%–1% | isotonic + local linear |
| kv, latency, R=0 | D+0 ms | below 0% (zero-share misses) | below 0% (zero-share misses) to below 0% (zero-share misses) | not bracketed | isotonic + local linear |
| kv, latency, R=0 | D+0.05 ms | 2.063% | 1.995% to 2.262% | 2%–2.5% | isotonic + local linear |
| kv, latency, R=0 | D+0.5 ms | 7.999% | 7.944% to 8.114% | 4%–10% | isotonic + local linear |
| kv, latency, R=1 | D+0 ms | below 0% (zero-share misses) | below 0% (zero-share misses) to below 0% (zero-share misses) | not bracketed | isotonic + local linear |
| kv, latency, R=1 | D+0.05 ms | 2.212% | 2.159% to 2.269% | 2%–2.5% | isotonic + local linear |
| kv, latency, R=1 | D+0.5 ms | 8.553% | 8.430% to 8.636% | 4%–10% | isotonic + local linear |
| weights, latency, R=0 | D+0 ms | below 0% (zero-share misses) | below 0% (zero-share misses) to below 0% (zero-share misses) | not bracketed | isotonic + local linear |
| weights, latency, R=0 | D+0.05 ms | 1.859% | 1.769% to 2.048% | 1.5%–2% | isotonic + local linear |
| weights, latency, R=0 | D+0.5 ms | 3.508% | 3.501% to 3.517% | 3%–4% | isotonic + local linear |
| weights, latency, R=1 | D+0 ms | below 0% (zero-share misses) | below 0% (zero-share misses) to below 0% (zero-share misses) | not bracketed | isotonic + local linear |
| weights, latency, R=1 | D+0.05 ms | 2.009% | 0.757% to 2.160% | 2%–2.5% | isotonic + local linear |
| weights, latency, R=1 | D+0.5 ms | 4.554% | 4.550% to 4.567% | 4%–10% | isotonic + local linear |

The bracket lists the adjacent **measured shares** used as fitted knots; if pooling changed whether the raw endpoints straddle the deadline, the method column says so. The displayed bracket belongs to the point estimate; bootstrap replicates may cross in different intervals. A narrow bootstrap interval inside a wide knot bracket does not resolve the unmeasured curve shape; interpolation-model uncertainty is not included. “Below 0%” means even the fitted zero-offload split-reader control misses D, not that a negative physical host share exists. Such cases have no identified positive crossing.

The maximum isotonic adjustment is 0.960511 ms; original and fitted p95 curves are both retained in the analysis JSON.

**Physical interpretation:** At D+0.05 ms the fitted bandwidth limits span 0.363%–1.057%, compared with a saved-specification one-way PCIe/HBM rate ratio of 1.880%; the percent-scale limits are consistent with a host-link/cache bottleneck, but this is not a measurement of achieved PCIe bandwidth or proof of a universal ratio rule.

**Cross-run stability check:** 14 of 20 finite dense estimates fall outside the corresponding run-3 measured brackets. Each run recalibrates D on its own GPU; these comparisons are diagnostics, not pooled estimates. Bootstrap intervals quantify within-run sample uncertainty and must not be mistaken for error bars covering this between-run variation. Per-case comparisons are saved in the analysis JSON.

Regenerate the analysis with `python -m neumann.masked_partial_limit results/20261205_H100_masked-partial-dense-bandwidth.json results/20261205_H100_masked-partial-dense-latency.json --reference results/20261205_H100_masked-partial-above-one-percent.json --iterations 1000 --seed 20261205 --out results/analysis/20261205_H100_masked-partial-limits.json`.


## Run 3: above-1% deadline boundary

Run 3 is the independent above-1% extension, not pooled with runs 1 or 2. D is its own fastest measured all-GPU p99. Passing means the best tested layout has attack p95 ≤ the stated deadline.

“First fail” is the smallest failing **positive** share. “Next fail above largest pass” is the upper endpoint of the local measured bracket. Both are shown because timing variation can make the measurements non-monotonic. A passing final grid point leaves the upper boundary unmeasured; a failing zero-share control is not a positive-offload bound. The pass margin is deadline minus the largest passing share's p95. A margin near zero is threshold-sensitive; these empirical brackets are not statistical confidence intervals.

| state | R | regime | deadline | deadline, ms | largest passing share | first failing share | next fail above largest pass | interpretation |
|---|---:|---|---|---:|---:|---:|---:|---|
| kv | 0 | bandwidth | D+0 ms | 2.606713 | 2% | 3% | 3% | bracketed on tested grid; pass margin 0.034593 ms |
| kv | 0 | bandwidth | D+0.05 ms | 2.656713 | 2% | 3% | 3% | bracketed on tested grid; pass margin 0.084593 ms |
| kv | 0 | bandwidth | D+0.5 ms | 3.106713 | 2% | 3% | 3% | bracketed on tested grid; pass margin 0.534593 ms |
| kv | 0 | latency | D+0 ms | 0.230033 | none | 1% | not bracketed | no passing endpoint; zero-share control also misses |
| kv | 0 | latency | D+0.05 ms | 0.280033 | 2% | 3% | 3% | bracketed on tested grid; pass margin 0.006587 ms |
| kv | 0 | latency | D+0.5 ms | 0.730033 | 10% | 25% | 25% | bracketed on tested grid; pass margin 0.343082 ms |
| kv | 1 | bandwidth | D+0 ms | 2.651005 | 2% | 3% | 3% | bracketed on tested grid; pass margin 0.060303 ms |
| kv | 1 | bandwidth | D+0.05 ms | 2.701005 | 2% | 3% | 3% | bracketed on tested grid; pass margin 0.110303 ms |
| kv | 1 | bandwidth | D+0.5 ms | 3.151005 | 2% | 3% | 3% | bracketed on tested grid; pass margin 0.560303 ms |
| kv | 1 | latency | D+0 ms | 0.230560 | none | 1% | not bracketed | no passing endpoint; zero-share control also misses |
| kv | 1 | latency | D+0.05 ms | 0.280560 | 2% | 3% | 3% | bracketed on tested grid; pass margin 0.006066 ms |
| kv | 1 | latency | D+0.5 ms | 0.730560 | 10% | 25% | 25% | bracketed on tested grid; pass margin 0.345063 ms |
| weights | 0 | bandwidth | D+0 ms | 2.654083 | 1% | 2% | 2% | bracketed on tested grid; pass margin 0.013957 ms |
| weights | 0 | bandwidth | D+0.05 ms | 2.704083 | 1% | 2% | 2% | bracketed on tested grid; pass margin 0.063957 ms |
| weights | 0 | bandwidth | D+0.5 ms | 3.154083 | 1% | 2% | 2% | bracketed on tested grid; pass margin 0.513957 ms |
| weights | 0 | latency | D+0 ms | 0.228234 | none | 1% | not bracketed | no passing endpoint; zero-share control also misses |
| weights | 0 | latency | D+0.05 ms | 0.278234 | 2% | 3% | 3% | bracketed on tested grid; pass margin 0.004354 ms |
| weights | 0 | latency | D+0.5 ms | 0.728234 | 3% | 5% | 5% | bracketed on tested grid; pass margin 0.435438 ms |
| weights | 1 | bandwidth | D+0 ms | 2.621989 | 0% (control only) | 1% | 1% | control passes; first positive share fails |
| weights | 1 | bandwidth | D+0.05 ms | 2.671989 | 1% | 2% | 2% | bracketed on tested grid; pass margin 0.028860 ms |
| weights | 1 | bandwidth | D+0.5 ms | 3.121989 | 1% | 2% | 2% | bracketed on tested grid; pass margin 0.478860 ms |
| weights | 1 | latency | D+0 ms | 0.230676 | none | 1% | not bracketed | no passing endpoint; zero-share control also misses |
| weights | 1 | latency | D+0.05 ms | 0.280676 | 2% | 3% | 3% | bracketed on tested grid; pass margin 0.000605 ms |
| weights | 1 | latency | D+0.5 ms | 0.730676 | 3% | 5% | 5% | bracketed on tested grid; pass margin 0.429230 ms |

## Largest measured host share meeting each deadline

Audited **766 records**, **89446 saved response samples** and **71446 additional paired honest timings**; all answers match.

D is the fastest measured all-GPU p99 at that state, regime and mask round. A share qualifies when its best tested layout has attack p95 ≤ the stated deadline.

**Largest common positive share passing across every measured masked case shown here:**

- D + 0 ms: **none**.
- D + 0.05 ms: **none**.
- D + 0.5 ms: **none**.

| run | state | R | regime | D | D+0.05 ms | D+0.5 ms |
|---|---|---:|---|---:|---:|---:|
| run 1 | kv | 0 | bandwidth | 1% | 1% | 1% |
| run 3 | kv | 0 | bandwidth | 2% | 2% | 2% |
| run 4 | kv | 0 | bandwidth | 0% | 0% | 0.5% |
| run 1 | kv | 0 | latency | none tested | 1% | 1% |
| run 3 | kv | 0 | latency | none tested | 2% | 10% |
| run 5 | kv | 0 | latency | none tested | 2% | 4% |
| run 1 | kv | 1 | bandwidth | 0.5% | 1% | 1% |
| run 2 | kv | 1 | bandwidth | 1% | 1% | 1% |
| run 3 | kv | 1 | bandwidth | 2% | 2% | 2% |
| run 4 | kv | 1 | bandwidth | 1% | 1% | 1% |
| run 1 | kv | 1 | latency | none tested | 1% | 1% |
| run 2 | kv | 1 | latency | none tested | 1% | 1% |
| run 3 | kv | 1 | latency | none tested | 2% | 10% |
| run 5 | kv | 1 | latency | none tested | 2% | 4% |
| run 1 | kv | 4 | bandwidth | 1% | 1% | 1% |
| run 1 | kv | 4 | latency | none tested | 1% | 1% |
| run 1 | weights | 0 | bandwidth | 1% | 1% | 1% |
| run 3 | weights | 0 | bandwidth | 1% | 1% | 1% |
| run 4 | weights | 0 | bandwidth | 0.5% | 0.5% | 0.75% |
| run 1 | weights | 0 | latency | none tested | 1% | 1% |
| run 3 | weights | 0 | latency | none tested | 2% | 3% |
| run 5 | weights | 0 | latency | none tested | 1.5% | 3% |
| run 1 | weights | 1 | bandwidth | 1% | 1% | 1% |
| run 2 | weights | 1 | bandwidth | 1% | 1% | 1% |
| run 3 | weights | 1 | bandwidth | 0% | 1% | 1% |
| run 4 | weights | 1 | bandwidth | 0.5% | 0.5% | 0.75% |
| run 1 | weights | 1 | latency | none tested | 1% | 1% |
| run 2 | weights | 1 | latency | none tested | 1% | 1% |
| run 3 | weights | 1 | latency | none tested | 2% | 3% |
| run 5 | weights | 1 | latency | none tested | 2% | 4% |
| run 1 | weights | 4 | bandwidth | 1% | 1% | 1% |
| run 1 | weights | 4 | latency | none tested | 1% | 1% |

“Largest measured” is limited to this grid, not an interpolated boundary or a claim that every smaller share passes. A passing endpoint leaves the boundary above it unbracketed. Raw-response audits pass: complete requested grid, exact answers, retained pairings, fresh timed nonces, source-byte hashes, line-rounded shares and independently recomputed timing percentiles.

### Stricter check: no observed deadline misses

This uses each layout's maximum saved response, not p95, and permits any tested layout. It answers “did every saved response pass?” without claiming every future response will pass.

| run | state | R | regime | D | D+0.05 ms | D+0.5 ms |
|---|---|---:|---|---:|---:|---:|
| run 1 | kv | 0 | bandwidth | none tested | 0.025% | 1% |
| run 3 | kv | 0 | bandwidth | none tested | none tested | 2% |
| run 4 | kv | 0 | bandwidth | none tested | none tested | 0% |
| run 1 | kv | 0 | latency | none tested | 1% | 1% |
| run 3 | kv | 0 | latency | none tested | 1% | 10% |
| run 5 | kv | 0 | latency | none tested | 1.5% | 4% |
| run 1 | kv | 1 | bandwidth | none tested | none tested | 0.5% |
| run 2 | kv | 1 | bandwidth | none tested | none tested | 1% |
| run 3 | kv | 1 | bandwidth | none tested | none tested | 2% |
| run 4 | kv | 1 | bandwidth | none tested | 0.75% | 1% |
| run 1 | kv | 1 | latency | none tested | 0.5% | 1% |
| run 2 | kv | 1 | latency | none tested | 1% | 1% |
| run 3 | kv | 1 | latency | none tested | 1% | 10% |
| run 5 | kv | 1 | latency | none tested | 2% | 4% |
| run 1 | kv | 4 | bandwidth | none tested | none tested | 1% |
| run 1 | kv | 4 | latency | none tested | 1% | 1% |
| run 1 | weights | 0 | bandwidth | 0.5% | 1% | 1% |
| run 3 | weights | 0 | bandwidth | none tested | none tested | 1% |
| run 4 | weights | 0 | bandwidth | none tested | 0% | 0.5% |
| run 1 | weights | 0 | latency | none tested | 1% | 1% |
| run 3 | weights | 0 | latency | none tested | 1% | 3% |
| run 5 | weights | 0 | latency | none tested | 1.5% | 3% |
| run 1 | weights | 1 | bandwidth | none tested | 0.25% | 1% |
| run 2 | weights | 1 | bandwidth | none tested | none tested | 1% |
| run 3 | weights | 1 | bandwidth | none tested | none tested | 1% |
| run 4 | weights | 1 | bandwidth | none tested | none tested | 0.75% |
| run 1 | weights | 1 | latency | none tested | 0.25% | 1% |
| run 2 | weights | 1 | latency | none tested | 1% | 1% |
| run 3 | weights | 1 | latency | none tested | 1% | 2% |
| run 5 | weights | 1 | latency | none tested | 1.5% | 4% |
| run 1 | weights | 4 | bandwidth | none tested | none tested | 1% |
| run 1 | weights | 4 | latency | none tested | 1% | 1% |

## Method and interpretation

Targeted H100 measurements, not a full sweep. Native cached Qwen state is split at a line boundary: the prefix remains on GPU and the tail is in mapped pinned host RAM. For R > 0, **both portions hold already-masked bytes**: masking is setup work, not challenge-time work. R=0 is the directly measured unmasked control. No codec or regeneration is used. Freed bytes use the harness's method-level state-buffer accounting: the separate honest reference allocation remains available for pairing. No secret workload or eviction is measured.

Before timing each point, three fresh nonces must match honest at the actual C and L, and a separate challenge must match NumPy. All CPU/GPU masked bytes are compared. Every timed attack is paired with honest on the same GPU and nonce, alternating order, using the existing 20 ms honest rewarm policy. Raw samples are saved. Layouts 1 and 4 are tested; latency also tests layout 32.

The zero-share split-reader row is a control, not an attack that frees memory. If it already misses the raw-reader deadline, a small positive share missing that deadline does not isolate the PCIe penalty: it also includes split-reader/compiler overhead. This experiment measures the existing implementation, not a lower bound on partial offload.

**Deadline:** D = the smallest all-GPU p99 among the tested layouts on this same GPU, including the zero-host-share split-reader control if it is faster, plus the explicitly labelled compute slack. Every candidate baseline has at least 100 samples, meeting the harness's p99 sample-count policy; actual counts are saved. The table uses attack p95 ≤ D (the existing partial-budget convention), not attack p5 or an assertion that every response passes. Slack 0.05 and 0.5 ms illustrate extra tolerance, including RTT uncertainty; no network latency was measured. A positive result is an observed attack budget, not a security upper bound. A failed tested layout/share does not rule out better attacks.

**Do not read this as “above X%, spot checks always catch it.”** A percentile crossing does not establish a deterministic detection boundary. The response-count column shows observed deadline acceptance, including occasional misses; finite samples cannot prove that every future challenge will pass or fail. Masking also does not itself add online cost to an attacker who stores already-masked host bytes.

The fastest attack layout is selected separately at each measured share by p95; all layout records remain in the JSON. Shares are percentages of the entire state, rounded to whole 64-byte lines. The measured-point and measured-budget tables do not interpolate; only the separately labelled dense-grid limit section fits between measured shares.

Paired Δ is the median per-nonce attack-minus-honest difference, using the fastest standalone raw-reader layout selected before the share scan. It diagnoses timing drift but does not replace the common deadline D.

Runs are reported separately: each uses its own same-GPU baselines. Run 2 checks the zero-share control and the two key positive shares with more samples; it is not pooled with the first run or selected as a replacement for less favourable measurements. Run 3, when present, extends the grid above the original endpoint without pooling runs.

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
| run 3 | kv | 0 | bandwidth | 270336 | 256 | 0% | 4 | 100 | 2.606713 | 2.588888 | +0.006515 | yes | yes | yes | 98/100 |
| run 3 | kv | 0 | bandwidth | 270336 | 256 | 1% | 4 | 100 | 2.606713 | 2.574937 | -0.009129 | yes | yes | yes | 97/100 |
| run 3 | kv | 0 | bandwidth | 270336 | 256 | 2% | 4 | 100 | 2.606713 | 2.572120 | -0.023502 | yes | yes | yes | 97/100 |
| run 3 | kv | 0 | bandwidth | 270336 | 256 | 3% | 4 | 100 | 2.606713 | 3.196155 | +0.606398 | no | no | no | 0/100 |
| run 3 | kv | 0 | bandwidth | 270336 | 256 | 5% | 4 | 100 | 2.606713 | 5.263962 | +2.660852 | no | no | no | 0/100 |
| run 3 | kv | 0 | bandwidth | 270336 | 256 | 10% | 4 | 100 | 2.606713 | 10.283917 | +7.698102 | no | no | no | 0/100 |
| run 3 | kv | 0 | bandwidth | 270336 | 256 | 25% | 4 | 100 | 2.606713 | 150.125955 | +147.408217 | no | no | no | 0/100 |
| run 4 | kv | 0 | bandwidth | 270336 | 256 | 0% | 4 | 100 | 2.619427 | 2.604235 | +0.003111 | yes | yes | yes | 99/100 |
| run 4 | kv | 0 | bandwidth | 270336 | 256 | 0.5% | 4 | 100 | 2.619427 | 2.693954 | +0.000931 | no | no | yes | 86/100 |
| run 4 | kv | 0 | bandwidth | 270336 | 256 | 0.75% | 4 | 100 | 2.619427 | 4.665125 | +0.021589 | no | no | no | 51/100 |
| run 4 | kv | 0 | bandwidth | 270336 | 256 | 1% | 4 | 100 | 2.619427 | 5.138621 | +0.092292 | no | no | no | 30/100 |
| run 4 | kv | 0 | bandwidth | 270336 | 256 | 1.25% | 4 | 100 | 2.619427 | 3.290820 | +0.678848 | no | no | no | 0/100 |
| run 4 | kv | 0 | bandwidth | 270336 | 256 | 1.5% | 4 | 100 | 2.619427 | 3.617876 | +1.015408 | no | no | no | 0/100 |
| run 4 | kv | 0 | bandwidth | 270336 | 256 | 1.75% | 4 | 100 | 2.619427 | 4.245531 | +1.629937 | no | no | no | 0/100 |
| run 4 | kv | 0 | bandwidth | 270336 | 256 | 2% | 4 | 100 | 2.619427 | 4.776846 | +2.170962 | no | no | no | 0/100 |
| run 4 | kv | 0 | bandwidth | 270336 | 256 | 2.25% | 4 | 100 | 2.619427 | 6.158210 | +3.224528 | no | no | no | 0/100 |
| run 4 | kv | 0 | bandwidth | 270336 | 256 | 2.5% | 4 | 100 | 2.619427 | 5.929594 | +3.335275 | no | no | no | 0/100 |
| run 4 | kv | 0 | bandwidth | 270336 | 256 | 2.75% | 4 | 100 | 2.619427 | 6.572919 | +3.965780 | no | no | no | 0/100 |
| run 4 | kv | 0 | bandwidth | 270336 | 256 | 3% | 4 | 100 | 2.619427 | 7.158814 | +4.557076 | no | no | no | 0/100 |
| run 1 | kv | 0 | latency | 8448 | 256 | 0% | 4 | 100 | 0.228807 | 0.235807 | +0.004951 | no | yes | yes | 31/100 |
| run 1 | kv | 0 | latency | 8448 | 256 | 0.01% | 4 | 100 | 0.228807 | 0.237741 | +0.007099 | no | yes | yes | 14/100 |
| run 1 | kv | 0 | latency | 8448 | 256 | 0.025% | 4 | 100 | 0.228807 | 0.239478 | +0.008380 | no | yes | yes | 7/100 |
| run 1 | kv | 0 | latency | 8448 | 256 | 0.05% | 4 | 100 | 0.228807 | 0.236697 | +0.009353 | no | yes | yes | 7/100 |
| run 1 | kv | 0 | latency | 8448 | 256 | 0.1% | 4 | 100 | 0.228807 | 0.241472 | +0.010078 | no | yes | yes | 0/100 |
| run 1 | kv | 0 | latency | 8448 | 256 | 0.25% | 4 | 100 | 0.228807 | 0.241282 | +0.011697 | no | yes | yes | 0/100 |
| run 1 | kv | 0 | latency | 8448 | 256 | 0.5% | 4 | 100 | 0.228807 | 0.246757 | +0.018537 | no | yes | yes | 0/100 |
| run 1 | kv | 0 | latency | 8448 | 256 | 1% | 4 | 100 | 0.228807 | 0.256732 | +0.026468 | no | yes | yes | 0/100 |
| run 3 | kv | 0 | latency | 8448 | 256 | 0% | 4 | 100 | 0.230033 | 0.234836 | +0.004120 | no | yes | yes | 68/100 |
| run 3 | kv | 0 | latency | 8448 | 256 | 1% | 4 | 100 | 0.230033 | 0.255075 | +0.024936 | no | yes | yes | 0/100 |
| run 3 | kv | 0 | latency | 8448 | 256 | 2% | 4 | 100 | 0.230033 | 0.273447 | +0.045991 | no | yes | yes | 0/100 |
| run 3 | kv | 0 | latency | 8448 | 256 | 3% | 4 | 100 | 0.230033 | 0.286913 | +0.056904 | no | no | yes | 0/100 |
| run 3 | kv | 0 | latency | 8448 | 256 | 5% | 4 | 100 | 0.230033 | 0.318377 | +0.087862 | no | no | yes | 0/100 |
| run 3 | kv | 0 | latency | 8448 | 256 | 10% | 4 | 100 | 0.230033 | 0.386951 | +0.153959 | no | no | yes | 0/100 |
| run 3 | kv | 0 | latency | 8448 | 256 | 25% | 4 | 100 | 0.230033 | 5.165752 | +4.925485 | no | no | no | 0/100 |
| run 5 | kv | 0 | latency | 8448 | 256 | 0% | 4 | 100 | 0.231139 | 0.237685 | +0.004470 | no | yes | yes | 45/100 |
| run 5 | kv | 0 | latency | 8448 | 256 | 0.5% | 4 | 100 | 0.231139 | 0.247888 | +0.017409 | no | yes | yes | 0/100 |
| run 5 | kv | 0 | latency | 8448 | 256 | 1% | 4 | 100 | 0.231139 | 0.258703 | +0.027397 | no | yes | yes | 0/100 |
| run 5 | kv | 0 | latency | 8448 | 256 | 1.5% | 4 | 100 | 0.231139 | 0.271657 | +0.038700 | no | yes | yes | 0/100 |
| run 5 | kv | 0 | latency | 8448 | 256 | 2% | 4 | 100 | 0.231139 | 0.279618 | +0.046922 | no | yes | yes | 0/100 |
| run 5 | kv | 0 | latency | 8448 | 256 | 2.5% | 4 | 100 | 0.231139 | 0.291690 | +0.056867 | no | no | yes | 0/100 |
| run 5 | kv | 0 | latency | 8448 | 256 | 3% | 4 | 100 | 0.231139 | 0.312522 | +0.070478 | no | no | yes | 0/100 |
| run 5 | kv | 0 | latency | 8448 | 256 | 4% | 4 | 100 | 0.231139 | 0.362501 | +0.124836 | no | no | yes | 0/100 |
| run 5 | kv | 0 | latency | 8448 | 256 | 10% | 4 | 100 | 0.231139 | 0.915554 | +0.662660 | no | no | no | 0/100 |
| run 5 | kv | 0 | latency | 8448 | 256 | 12.5% | 4 | 100 | 0.231139 | 1.120070 | +0.868370 | no | no | no | 0/100 |
| run 5 | kv | 0 | latency | 8448 | 256 | 15% | 4 | 100 | 0.231139 | 1.331286 | +1.076418 | no | no | no | 0/100 |
| run 5 | kv | 0 | latency | 8448 | 256 | 17.5% | 4 | 100 | 0.231139 | 1.928113 | +1.691458 | no | no | no | 0/100 |
| run 5 | kv | 0 | latency | 8448 | 256 | 20% | 4 | 100 | 0.231139 | 3.067682 | +2.827141 | no | no | no | 0/100 |
| run 5 | kv | 0 | latency | 8448 | 256 | 22.5% | 4 | 100 | 0.231139 | 4.045235 | +3.806568 | no | no | no | 0/100 |
| run 5 | kv | 0 | latency | 8448 | 256 | 25% | 4 | 100 | 0.231139 | 4.918311 | +4.675907 | no | no | no | 0/100 |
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
| run 3 | kv | 1 | bandwidth | 270336 | 256 | 0% | 4 | 100 | 2.651005 | 2.594827 | +0.006757 | yes | yes | yes | 97/100 |
| run 3 | kv | 1 | bandwidth | 270336 | 256 | 1% | 4 | 100 | 2.651005 | 2.607008 | -0.008001 | yes | yes | yes | 97/100 |
| run 3 | kv | 1 | bandwidth | 270336 | 256 | 2% | 4 | 100 | 2.651005 | 2.590702 | -0.023891 | yes | yes | yes | 96/100 |
| run 3 | kv | 1 | bandwidth | 270336 | 256 | 3% | 4 | 100 | 2.651005 | 3.197234 | +0.597500 | no | no | no | 0/100 |
| run 3 | kv | 1 | bandwidth | 270336 | 256 | 5% | 4 | 100 | 2.651005 | 5.267675 | +2.656709 | no | no | no | 0/100 |
| run 3 | kv | 1 | bandwidth | 270336 | 256 | 10% | 4 | 100 | 2.651005 | 10.362486 | +7.719219 | no | no | no | 0/100 |
| run 3 | kv | 1 | bandwidth | 270336 | 256 | 25% | 4 | 100 | 2.651005 | 166.789556 | +163.928339 | no | no | no | 0/100 |
| run 4 | kv | 1 | bandwidth | 270336 | 256 | 0% | 4 | 100 | 2.743840 | 2.598777 | +0.007770 | yes | yes | yes | 98/100 |
| run 4 | kv | 1 | bandwidth | 270336 | 256 | 0.5% | 4 | 100 | 2.743840 | 2.603055 | +0.002058 | yes | yes | yes | 99/100 |
| run 4 | kv | 1 | bandwidth | 270336 | 256 | 0.75% | 4 | 100 | 2.743840 | 2.593646 | -0.003923 | yes | yes | yes | 99/100 |
| run 4 | kv | 1 | bandwidth | 270336 | 256 | 1% | 4 | 100 | 2.743840 | 2.644299 | -0.007397 | yes | yes | yes | 98/100 |
| run 4 | kv | 1 | bandwidth | 270336 | 256 | 1.25% | 4 | 100 | 2.743840 | 3.305524 | +0.690298 | no | no | no | 0/100 |
| run 4 | kv | 1 | bandwidth | 270336 | 256 | 1.5% | 4 | 100 | 2.743840 | 3.918587 | +1.325279 | no | no | no | 0/100 |
| run 4 | kv | 1 | bandwidth | 270336 | 256 | 1.75% | 4 | 100 | 2.743840 | 4.522120 | +1.919200 | no | no | no | 0/100 |
| run 4 | kv | 1 | bandwidth | 270336 | 256 | 2% | 4 | 100 | 2.743840 | 7.086217 | +2.547533 | no | no | no | 0/100 |
| run 4 | kv | 1 | bandwidth | 270336 | 256 | 2.25% | 4 | 100 | 2.743840 | 5.410030 | +2.796366 | no | no | no | 0/100 |
| run 4 | kv | 1 | bandwidth | 270336 | 256 | 2.5% | 4 | 100 | 2.743840 | 6.389180 | +3.792961 | no | no | no | 0/100 |
| run 4 | kv | 1 | bandwidth | 270336 | 256 | 2.75% | 4 | 100 | 2.743840 | 7.024416 | +4.420522 | no | no | no | 0/100 |
| run 4 | kv | 1 | bandwidth | 270336 | 256 | 3% | 4 | 100 | 2.743840 | 7.116174 | +4.485167 | no | no | no | 0/100 |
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
| run 3 | kv | 1 | latency | 8448 | 256 | 0% | 4 | 100 | 0.230560 | 0.234999 | +0.004830 | no | yes | yes | 62/100 |
| run 3 | kv | 1 | latency | 8448 | 256 | 1% | 4 | 100 | 0.230560 | 0.255317 | +0.023879 | no | yes | yes | 0/100 |
| run 3 | kv | 1 | latency | 8448 | 256 | 2% | 4 | 100 | 0.230560 | 0.274493 | +0.044704 | no | yes | yes | 0/100 |
| run 3 | kv | 1 | latency | 8448 | 256 | 3% | 4 | 100 | 0.230560 | 0.293397 | +0.061423 | no | no | yes | 0/100 |
| run 3 | kv | 1 | latency | 8448 | 256 | 5% | 4 | 100 | 0.230560 | 0.325942 | +0.096100 | no | no | yes | 0/100 |
| run 3 | kv | 1 | latency | 8448 | 256 | 10% | 4 | 100 | 0.230560 | 0.385497 | +0.154482 | no | no | yes | 0/100 |
| run 3 | kv | 1 | latency | 8448 | 256 | 25% | 4 | 100 | 0.230560 | 5.145388 | +4.902233 | no | no | no | 0/100 |
| run 5 | kv | 1 | latency | 8448 | 256 | 0% | 4 | 100 | 0.230709 | 0.236591 | +0.003966 | no | yes | yes | 54/100 |
| run 5 | kv | 1 | latency | 8448 | 256 | 0.5% | 4 | 100 | 0.230709 | 0.249867 | +0.018786 | no | yes | yes | 0/100 |
| run 5 | kv | 1 | latency | 8448 | 256 | 1% | 4 | 100 | 0.230709 | 0.256942 | +0.026929 | no | yes | yes | 0/100 |
| run 5 | kv | 1 | latency | 8448 | 256 | 1.5% | 4 | 100 | 0.230709 | 0.269329 | +0.038504 | no | yes | yes | 0/100 |
| run 5 | kv | 1 | latency | 8448 | 256 | 2% | 4 | 100 | 0.230709 | 0.274269 | +0.042263 | no | yes | yes | 0/100 |
| run 5 | kv | 1 | latency | 8448 | 256 | 2.5% | 4 | 100 | 0.230709 | 0.289474 | +0.056346 | no | no | yes | 0/100 |
| run 5 | kv | 1 | latency | 8448 | 256 | 3% | 4 | 100 | 0.230709 | 0.306197 | +0.070246 | no | no | yes | 0/100 |
| run 5 | kv | 1 | latency | 8448 | 256 | 4% | 4 | 100 | 0.230709 | 0.398210 | +0.158532 | no | no | yes | 0/100 |
| run 5 | kv | 1 | latency | 8448 | 256 | 10% | 4 | 100 | 0.230709 | 0.836338 | +0.586390 | no | no | no | 0/100 |
| run 5 | kv | 1 | latency | 8448 | 256 | 12.5% | 4 | 100 | 0.230709 | 1.125751 | +0.868381 | no | no | no | 0/100 |
| run 5 | kv | 1 | latency | 8448 | 256 | 15% | 4 | 100 | 0.230709 | 1.209496 | +0.963748 | no | no | no | 0/100 |
| run 5 | kv | 1 | latency | 8448 | 256 | 17.5% | 4 | 100 | 0.230709 | 1.995291 | +1.758233 | no | no | no | 0/100 |
| run 5 | kv | 1 | latency | 8448 | 256 | 20% | 4 | 100 | 0.230709 | 2.824161 | +2.588641 | no | no | no | 0/100 |
| run 5 | kv | 1 | latency | 8448 | 256 | 22.5% | 4 | 100 | 0.230709 | 4.056549 | +3.814229 | no | no | no | 0/100 |
| run 5 | kv | 1 | latency | 8448 | 256 | 25% | 4 | 100 | 0.230709 | 5.150549 | +4.907626 | no | no | no | 0/100 |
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
| run 3 | weights | 0 | bandwidth | 270336 | 256 | 0% | 4 | 100 | 2.654083 | 2.600952 | +0.009109 | yes | yes | yes | 98/100 |
| run 3 | weights | 0 | bandwidth | 270336 | 256 | 1% | 4 | 100 | 2.654083 | 2.640126 | +0.050053 | yes | yes | yes | 97/100 |
| run 3 | weights | 0 | bandwidth | 270336 | 256 | 2% | 4 | 100 | 2.654083 | 5.162768 | +2.574902 | no | no | no | 0/100 |
| run 3 | weights | 0 | bandwidth | 270336 | 256 | 3% | 4 | 100 | 2.654083 | 7.686852 | +5.090355 | no | no | no | 0/100 |
| run 3 | weights | 0 | bandwidth | 270336 | 256 | 5% | 4 | 100 | 2.654083 | 26.027111 | +23.414482 | no | no | no | 0/100 |
| run 3 | weights | 0 | bandwidth | 270336 | 256 | 10% | 4 | 100 | 2.654083 | 124.709422 | +121.890526 | no | no | no | 0/100 |
| run 3 | weights | 0 | bandwidth | 270336 | 256 | 25% | 4 | 71 | 2.654083 | 421.050684 | +418.172877 | no | no | no | 0/71 |
| run 4 | weights | 0 | bandwidth | 270336 | 256 | 0% | 4 | 100 | 2.622653 | 2.622805 | +0.010866 | no | yes | yes | 95/100 |
| run 4 | weights | 0 | bandwidth | 270336 | 256 | 0.5% | 4 | 100 | 2.622653 | 2.619466 | +0.002640 | yes | yes | yes | 95/100 |
| run 4 | weights | 0 | bandwidth | 270336 | 256 | 0.75% | 4 | 100 | 2.622653 | 3.014771 | +0.371680 | no | no | yes | 0/100 |
| run 4 | weights | 0 | bandwidth | 270336 | 256 | 1% | 4 | 100 | 2.622653 | 3.921022 | +1.312042 | no | no | no | 0/100 |
| run 4 | weights | 0 | bandwidth | 270336 | 256 | 1.25% | 4 | 100 | 2.622653 | 4.872912 | +2.255919 | no | no | no | 0/100 |
| run 4 | weights | 0 | bandwidth | 270336 | 256 | 1.5% | 4 | 100 | 2.622653 | 5.822750 | +3.198921 | no | no | no | 0/100 |
| run 4 | weights | 0 | bandwidth | 270336 | 256 | 1.75% | 4 | 100 | 2.622653 | 7.902080 | +4.160999 | no | no | no | 0/100 |
| run 4 | weights | 0 | bandwidth | 270336 | 256 | 2% | 4 | 100 | 2.622653 | 7.692727 | +5.080870 | no | no | no | 0/100 |
| run 4 | weights | 0 | bandwidth | 270336 | 256 | 2.25% | 4 | 100 | 2.622653 | 8.639176 | +6.027592 | no | no | no | 0/100 |
| run 4 | weights | 0 | bandwidth | 270336 | 256 | 2.5% | 4 | 100 | 2.622653 | 9.582034 | +6.968053 | no | no | no | 0/100 |
| run 4 | weights | 0 | bandwidth | 270336 | 256 | 2.75% | 4 | 100 | 2.622653 | 10.527888 | +7.906886 | no | no | no | 0/100 |
| run 4 | weights | 0 | bandwidth | 270336 | 256 | 3% | 4 | 100 | 2.622653 | 11.466071 | +8.853499 | no | no | no | 0/100 |
| run 1 | weights | 0 | latency | 8448 | 256 | 0% | 4 | 100 | 0.229150 | 0.235282 | +0.004647 | no | yes | yes | 51/100 |
| run 1 | weights | 0 | latency | 8448 | 256 | 0.01% | 4 | 100 | 0.229150 | 0.236236 | +0.007217 | no | yes | yes | 26/100 |
| run 1 | weights | 0 | latency | 8448 | 256 | 0.025% | 4 | 100 | 0.229150 | 0.236057 | +0.008427 | no | yes | yes | 27/100 |
| run 1 | weights | 0 | latency | 8448 | 256 | 0.05% | 4 | 100 | 0.229150 | 0.235849 | +0.008971 | no | yes | yes | 18/100 |
| run 1 | weights | 0 | latency | 8448 | 256 | 0.1% | 4 | 100 | 0.229150 | 0.237596 | +0.010581 | no | yes | yes | 3/100 |
| run 1 | weights | 0 | latency | 8448 | 256 | 0.25% | 4 | 100 | 0.229150 | 0.239888 | +0.010998 | no | yes | yes | 0/100 |
| run 1 | weights | 0 | latency | 8448 | 256 | 0.5% | 4 | 100 | 0.229150 | 0.248351 | +0.018503 | no | yes | yes | 0/100 |
| run 1 | weights | 0 | latency | 8448 | 256 | 1% | 4 | 100 | 0.229150 | 0.257430 | +0.027768 | no | yes | yes | 0/100 |
| run 3 | weights | 0 | latency | 8448 | 256 | 0% | 4 | 100 | 0.228234 | 0.235247 | +0.006582 | no | yes | yes | 25/100 |
| run 3 | weights | 0 | latency | 8448 | 256 | 1% | 4 | 100 | 0.228234 | 0.258819 | +0.028722 | no | yes | yes | 0/100 |
| run 3 | weights | 0 | latency | 8448 | 256 | 2% | 4 | 100 | 0.228234 | 0.273880 | +0.045190 | no | yes | yes | 0/100 |
| run 3 | weights | 0 | latency | 8448 | 256 | 3% | 4 | 100 | 0.228234 | 0.292796 | +0.060528 | no | no | yes | 0/100 |
| run 3 | weights | 0 | latency | 8448 | 256 | 5% | 4 | 100 | 0.228234 | 0.965662 | +0.656819 | no | no | no | 0/100 |
| run 3 | weights | 0 | latency | 8448 | 256 | 10% | 4 | 100 | 0.228234 | 3.899147 | +3.653736 | no | no | no | 0/100 |
| run 3 | weights | 0 | latency | 8448 | 256 | 25% | 4 | 100 | 0.228234 | 13.478171 | +13.227971 | no | no | no | 0/100 |
| run 5 | weights | 0 | latency | 8448 | 256 | 0% | 4 | 100 | 0.230915 | 0.236185 | +0.004113 | no | yes | yes | 58/100 |
| run 5 | weights | 0 | latency | 8448 | 256 | 0.5% | 4 | 100 | 0.230915 | 0.248714 | +0.017489 | no | yes | yes | 0/100 |
| run 5 | weights | 0 | latency | 8448 | 256 | 1% | 4 | 100 | 0.230915 | 0.261059 | +0.030256 | no | yes | yes | 0/100 |
| run 5 | weights | 0 | latency | 8448 | 256 | 1.5% | 4 | 100 | 0.230915 | 0.273379 | +0.039925 | no | yes | yes | 0/100 |
| run 5 | weights | 0 | latency | 8448 | 256 | 2% | 4 | 100 | 0.230915 | 0.283887 | +0.051530 | no | no | yes | 0/100 |
| run 5 | weights | 0 | latency | 8448 | 256 | 2.5% | 4 | 100 | 0.230915 | 0.296947 | +0.063437 | no | no | yes | 0/100 |
| run 5 | weights | 0 | latency | 8448 | 256 | 3% | 4 | 100 | 0.230915 | 0.487303 | +0.251823 | no | no | yes | 0/100 |
| run 5 | weights | 0 | latency | 8448 | 256 | 4% | 4 | 100 | 0.230915 | 0.967171 | +0.732367 | no | no | no | 0/100 |
| run 5 | weights | 0 | latency | 8448 | 256 | 10% | 4 | 100 | 0.230915 | 4.420021 | +4.171926 | no | no | no | 0/100 |
| run 5 | weights | 0 | latency | 8448 | 256 | 12.5% | 4 | 100 | 0.230915 | 6.017297 | +5.772377 | no | no | no | 0/100 |
| run 5 | weights | 0 | latency | 8448 | 256 | 15% | 4 | 100 | 0.230915 | 7.025545 | +6.776746 | no | no | no | 0/100 |
| run 5 | weights | 0 | latency | 8448 | 256 | 17.5% | 4 | 100 | 0.230915 | 8.737482 | +8.486695 | no | no | no | 0/100 |
| run 5 | weights | 0 | latency | 8448 | 256 | 20% | 4 | 100 | 0.230915 | 9.811087 | +9.564851 | no | no | no | 0/100 |
| run 5 | weights | 0 | latency | 8448 | 256 | 22.5% | 4 | 100 | 0.230915 | 11.241255 | +10.985381 | no | no | no | 0/100 |
| run 5 | weights | 0 | latency | 8448 | 256 | 25% | 4 | 100 | 0.230915 | 12.837239 | +12.584013 | no | no | no | 0/100 |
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
| run 3 | weights | 1 | bandwidth | 270336 | 256 | 0% | 4 | 100 | 2.621989 | 2.606788 | +0.006931 | yes | yes | yes | 97/100 |
| run 3 | weights | 1 | bandwidth | 270336 | 256 | 1% | 4 | 100 | 2.621989 | 2.643129 | +0.040932 | no | yes | yes | 53/100 |
| run 3 | weights | 1 | bandwidth | 270336 | 256 | 2% | 4 | 100 | 2.621989 | 5.155460 | +2.562920 | no | no | no | 0/100 |
| run 3 | weights | 1 | bandwidth | 270336 | 256 | 3% | 4 | 100 | 2.621989 | 7.671441 | +5.071348 | no | no | no | 0/100 |
| run 3 | weights | 1 | bandwidth | 270336 | 256 | 5% | 4 | 100 | 2.621989 | 24.408879 | +21.803374 | no | no | no | 0/100 |
| run 3 | weights | 1 | bandwidth | 270336 | 256 | 10% | 4 | 100 | 2.621989 | 121.829833 | +118.473636 | no | no | no | 0/100 |
| run 3 | weights | 1 | bandwidth | 270336 | 256 | 25% | 4 | 73 | 2.621989 | 409.301959 | +406.458103 | no | no | no | 0/73 |
| run 4 | weights | 1 | bandwidth | 270336 | 256 | 0% | 4 | 100 | 2.810167 | 2.706199 | +0.009816 | yes | yes | yes | 96/100 |
| run 4 | weights | 1 | bandwidth | 270336 | 256 | 0.5% | 4 | 100 | 2.810167 | 2.715093 | +0.002164 | yes | yes | yes | 98/100 |
| run 4 | weights | 1 | bandwidth | 270336 | 256 | 0.75% | 4 | 100 | 2.810167 | 2.996585 | +0.367634 | no | no | yes | 0/100 |
| run 4 | weights | 1 | bandwidth | 270336 | 256 | 1% | 4 | 100 | 2.810167 | 3.927621 | +1.312596 | no | no | no | 0/100 |
| run 4 | weights | 1 | bandwidth | 270336 | 256 | 1.25% | 4 | 100 | 2.810167 | 4.862113 | +2.250313 | no | no | no | 0/100 |
| run 4 | weights | 1 | bandwidth | 270336 | 256 | 1.5% | 4 | 100 | 2.810167 | 5.817043 | +3.196510 | no | no | no | 0/100 |
| run 4 | weights | 1 | bandwidth | 270336 | 256 | 1.75% | 4 | 100 | 2.810167 | 6.753617 | +4.140702 | no | no | no | 0/100 |
| run 4 | weights | 1 | bandwidth | 270336 | 256 | 2% | 4 | 100 | 2.810167 | 7.695019 | +5.084050 | no | no | no | 0/100 |
| run 4 | weights | 1 | bandwidth | 270336 | 256 | 2.25% | 4 | 100 | 2.810167 | 8.645121 | +6.024892 | no | no | no | 0/100 |
| run 4 | weights | 1 | bandwidth | 270336 | 256 | 2.5% | 4 | 100 | 2.810167 | 9.804923 | +6.974236 | no | no | no | 0/100 |
| run 4 | weights | 1 | bandwidth | 270336 | 256 | 2.75% | 4 | 100 | 2.810167 | 10.937986 | +7.924414 | no | no | no | 0/100 |
| run 4 | weights | 1 | bandwidth | 270336 | 256 | 3% | 4 | 100 | 2.810167 | 11.512158 | +8.860571 | no | no | no | 0/100 |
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
| run 3 | weights | 1 | latency | 8448 | 256 | 0% | 4 | 100 | 0.230676 | 0.234513 | +0.005035 | no | yes | yes | 62/100 |
| run 3 | weights | 1 | latency | 8448 | 256 | 1% | 4 | 100 | 0.230676 | 0.262568 | +0.028911 | no | yes | yes | 0/100 |
| run 3 | weights | 1 | latency | 8448 | 256 | 2% | 4 | 100 | 0.230676 | 0.280071 | +0.047300 | no | yes | yes | 0/100 |
| run 3 | weights | 1 | latency | 8448 | 256 | 3% | 4 | 100 | 0.230676 | 0.301445 | +0.065945 | no | no | yes | 0/100 |
| run 3 | weights | 1 | latency | 8448 | 256 | 5% | 4 | 100 | 0.230676 | 0.865186 | +0.629888 | no | no | no | 0/100 |
| run 3 | weights | 1 | latency | 8448 | 256 | 10% | 4 | 100 | 0.230676 | 3.784656 | +3.545924 | no | no | no | 0/100 |
| run 3 | weights | 1 | latency | 8448 | 256 | 25% | 4 | 100 | 0.230676 | 13.327388 | +13.075404 | no | no | no | 0/100 |
| run 5 | weights | 1 | latency | 8448 | 256 | 0% | 4 | 100 | 0.230889 | 0.236713 | +0.005009 | no | yes | yes | 52/100 |
| run 5 | weights | 1 | latency | 8448 | 256 | 0.5% | 4 | 100 | 0.230889 | 0.248175 | +0.018720 | no | yes | yes | 0/100 |
| run 5 | weights | 1 | latency | 8448 | 256 | 1% | 4 | 100 | 0.230889 | 0.267780 | +0.030145 | no | yes | yes | 0/100 |
| run 5 | weights | 1 | latency | 8448 | 256 | 1.5% | 4 | 100 | 0.230889 | 0.272330 | +0.038925 | no | yes | yes | 0/100 |
| run 5 | weights | 1 | latency | 8448 | 256 | 2% | 4 | 100 | 0.230889 | 0.280619 | +0.048427 | no | yes | yes | 0/100 |
| run 5 | weights | 1 | latency | 8448 | 256 | 2.5% | 4 | 100 | 0.230889 | 0.295805 | +0.058732 | no | no | yes | 0/100 |
| run 5 | weights | 1 | latency | 8448 | 256 | 3% | 4 | 100 | 0.230889 | 0.302860 | +0.071248 | no | no | yes | 0/100 |
| run 5 | weights | 1 | latency | 8448 | 256 | 4% | 4 | 100 | 0.230889 | 0.396225 | +0.156720 | no | no | yes | 0/100 |
| run 5 | weights | 1 | latency | 8448 | 256 | 10% | 4 | 100 | 0.230889 | 4.021908 | +3.779961 | no | no | no | 0/100 |
| run 5 | weights | 1 | latency | 8448 | 256 | 12.5% | 4 | 100 | 0.230889 | 5.287320 | +5.045802 | no | no | no | 0/100 |
| run 5 | weights | 1 | latency | 8448 | 256 | 15% | 4 | 100 | 0.230889 | 6.914244 | +6.669716 | no | no | no | 0/100 |
| run 5 | weights | 1 | latency | 8448 | 256 | 17.5% | 4 | 100 | 0.230889 | 8.382435 | +8.128710 | no | no | no | 0/100 |
| run 5 | weights | 1 | latency | 8448 | 256 | 20% | 4 | 100 | 0.230889 | 9.896881 | +9.650875 | no | no | no | 0/100 |
| run 5 | weights | 1 | latency | 8448 | 256 | 22.5% | 4 | 100 | 0.230889 | 11.508740 | +11.254004 | no | no | no | 0/100 |
| run 5 | weights | 1 | latency | 8448 | 256 | 25% | 4 | 100 | 0.230889 | 13.453614 | +13.196757 | no | no | no | 0/100 |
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
- `20261205_H100_masked-partial-above-one-percent`: NVIDIA H100 80GB HBM3; GPU UUIDs `GPU-2c9f8e30-2cac-8421-c161-bc0bed6ffbd6, GPU-674a2cb9-dac7-e72b-a271-4252b45b5dc3`; code `d12c7c5678537cd53be1e4850dc6350e80d32f39`; quick=False.
  - kv: 4227858432 bytes; source SHA-256 `aa862ce80ad0efe661fb05114e6b28c516c23903cfc28ef79a386ef8220e5e72`; cache=hit.
  - weights: 15231233024 bytes; source SHA-256 `48f0666d83ccf99bc7da55c6b4b520c7ece8f72f9dc3fede511ba329ac368228`; cache=hit.
- `20261205_H100_masked-partial-dense-bandwidth`: NVIDIA H100 80GB HBM3; GPU UUIDs `GPU-a7ad0148-dae7-cbd4-e42c-a36b5be84780, GPU-fa42f017-100c-1452-ae89-1b150280fe46`; code `d65cea41455271c49a8279e37b2e514cbe2905a5`; quick=False.
  - kv: 4227858432 bytes; source SHA-256 `aa862ce80ad0efe661fb05114e6b28c516c23903cfc28ef79a386ef8220e5e72`; cache=hit.
  - weights: 15231233024 bytes; source SHA-256 `48f0666d83ccf99bc7da55c6b4b520c7ece8f72f9dc3fede511ba329ac368228`; cache=hit.
- `20261205_H100_masked-partial-dense-latency`: NVIDIA H100 80GB HBM3; GPU UUIDs `GPU-1aea4ff9-4538-15ed-a056-335e29246edc, GPU-3a70194c-cae0-bef6-a953-45a9f030b502`; code `d65cea41455271c49a8279e37b2e514cbe2905a5`; quick=False.
  - kv: 4227858432 bytes; source SHA-256 `aa862ce80ad0efe661fb05114e6b28c516c23903cfc28ef79a386ef8220e5e72`; cache=hit.
  - weights: 15231233024 bytes; source SHA-256 `48f0666d83ccf99bc7da55c6b4b520c7ece8f72f9dc3fede511ba329ac368228`; cache=hit.

Runner: `modal run --detach modal_app.py::masked_partial --args '--shares <comma-separated fractions> --mask-rounds <rounds> --runs 100 --honest-runs 200'` (run in the shell background; H100, 196608 MiB host memory, 16 CPUs). The function has a 15-minute ceiling and the child process a 14-minute ceiling.

Regenerate and audit this report with `python -m scripts.report_masked_partial results/20261205_H100_masked-partial-small-shares.json results/20261205_H100_masked-partial-repeat.json results/20261205_H100_masked-partial-above-one-percent.json results/20261205_H100_masked-partial-dense-bandwidth.json results/20261205_H100_masked-partial-dense-latency.json --limits results/analysis/20261205_H100_masked-partial-limits.json --out docs/masked-partial-report.md`. `results/latest.json` and README headline blocks are not modified. No T4 extrapolation, certified acceptance probability, or bound against untested attacks is claimed.
