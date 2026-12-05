# Drift and deadline sensitivity review

For the VCF engineer. Read-only review of immutable final saved runs; no new measurements.

## Interpretation

- Drift = paired-honest median / designated stride-one honest median − one, matched by state/C/L/R. Both honest measurements use the same layout, even when the attack uses another stride. The designated baseline follows `report.honest_records`, not the luckiest duplicate.
- Shards can use different physical GPUs of the same model. Drift mixes inter-device variation and execution history; it is not an isolated clock effect. Post-point clocks are snapshots after the attack/paired-honest point, not clocks measured throughout either timing.
- Largest-overall rows include all lengths; host-overhead and long-chain subsets are shown separately (rows may repeat). L=0 reads no state: its host/launch-overhead outliers are not evidence of long-chain memory-read drift. Masked long-chain drift is not an unmasked correction.
- Strongest means lowest saved p5 among valid tested memory-freeing full cheats, excluding calibration and partial cheats retaining a positive raw honest fraction. Honest edge uses the best designated layout's p99 with at least 100 samples, otherwise p95, as in `report.honest_edge`. Gap = cheat p5 − honest edge; this is not the median of paired differences.
- **Illustrative 5%-of-honest-edge sensitivity screen (parameter):** perturbation = parameter × honest edge; illustrative remaining = gap − saved assumed network uncertainty − perturbation. A positive observed network-adjusted gap that becomes nonpositive is **threshold fragile**. This parameter is **NOT measured uncertainty or a correction**.
- Never normalize times by drift: CPU/GPU mixtures and different attack/edge layouts make that invalid. All observed gaps below remain unmodified. The screen is not a drift-derived bound.
- These empirical quantile separations cover only tested attacks and assumed hardware/network conditions. They do not certify false-accept or false-reject rates or security lower bounds. An audit pass verifies saved-run coverage/correctness, not those rates.

## Tesla T4

- Source: [20261205T022901106322Z_Tesla-T4_t4_sharded14.json](../results/20261205T022901106322Z_Tesla-T4_t4_sharded14.json); run `20261205T022901106322Z_Tesla-T4_t4_sharded14`.
- SHA-256: `cd0593a967114c8a67387bc4455f22f76e558cc7fbc0013743897e6cfd66c39f`.
- Saved commit `dc7972068157d4cca9eed04b239fc6470dce1e7d`; group `20261205T030103_T4_t4_overnight-final`; full group audit **passes**, 14/14 shards.
- Long-chain cutoff from `config.partial_length`: L ≥ 256; saved assumed network uncertainty: 0.5 ms (not measured).

### Largest absolute paired-honest drift diagnostics

| selection | attack (layout/parameters) | state / C / L / R | paired honest ms | designated honest ms | drift | post-point SM / memory clocks | baseline post-point clocks |
|---|---|---|---:|---:|---:|---|---|
| largest overall | mask_regen_bulk/s1 | kv / 40960 / 256 / 4 | 11.673392 | 7.141132 | +63.47% | 1275 MHz / 5000 MHz | 1440 MHz / 5000 MHz |
| largest overall | mask_regen_bulk/s1 | kv / 40960 / 256 / 1 | 10.557524 | 7.113185 | +48.42% | 1245 MHz / 5000 MHz | 1455 MHz / 5000 MHz |
| largest overall | hybrid_compress_perread@cpu1.0/s1 | kv / 1280 / 16 / 0 | 0.040722 | 0.053471 | -23.84% | 1590 MHz / 5000 MHz | 810 MHz / 5000 MHz |
| host overhead | offload_zerocopy/s1 | weights / 40960 / 0 / 0 | 0.030243 | 0.032123 | -5.85% | 1590 MHz / 5000 MHz | 585 MHz / 5000 MHz |
| long unmasked | compress_bulk/s1 | weights / 1280 / 1024 / 0 | 1.087311 | 1.002673 | +8.44% | 1380 MHz / 5000 MHz | 1575 MHz / 5000 MHz |
| long unmasked | compress_bulk/s1 | weights / 1280 / 256 / 0 | 0.291628 | 0.270389 | +7.86% | 1485 MHz / 5000 MHz | 1590 MHz / 5000 MHz |
| long masked | mask_regen_bulk/s1 | kv / 40960 / 256 / 4 | 11.673392 | 7.141132 | +63.47% | 1275 MHz / 5000 MHz | 1440 MHz / 5000 MHz |
| long masked | mask_regen_bulk/s1 | kv / 40960 / 256 / 1 | 10.557524 | 7.113185 | +48.42% | 1245 MHz / 5000 MHz | 1455 MHz / 5000 MHz |

### Unmasked long-chain sensitivity

| state / C / L / R | regime | strongest tested full cheat | honest edge ms (stride) | gap ms | gap − assumed network ms | matched stride-one drift | illustrative perturbation ms | illustrative remaining ms | screen |
|---|---|---|---:|---:|---:|---:|---:|---:|---|
| kv / 1280 / 256 / 0 | latency | compress_cooperative/s4 | 0.273373 (s4) | 0.108164 | -0.391836 | +1.08% | 0.013669 | -0.405504 | no window at network assumption |
| kv / 1280 / 1024 / 0 | latency | compress_cooperative/s4 | 0.984768 (s4) | 0.454165 | -0.045835 | +0.42% | 0.049238 | -0.095074 | no window at network assumption |
| kv / 40960 / 256 / 0 | bandwidth | hybrid_compress_perread@cpu0.2/s1 | 5.430893 (s4) | 0.588989 | +0.088989 | +2.42% | 0.271545 | -0.182555 | threshold fragile |
| kv / 40960 / 1024 / 0 | bandwidth | hybrid_compress_perread@cpu0.2/s1 | 21.566534 (s4) | 2.407758 | +1.907758 | +1.20% | 1.078327 | +0.829431 | survives screen |
| weights / 1280 / 256 / 0 | latency | compress_cooperative/s4 | 0.271275 (s4) | 0.094537 | -0.405463 | +1.70% | 0.013564 | -0.419027 | no window at network assumption |
| weights / 1280 / 1024 / 0 | latency | compress_cooperative/s4 | 0.974750 (s4) | 0.415570 | -0.084430 | +2.07% | 0.048737 | -0.133167 | no window at network assumption |
| weights / 40960 / 256 / 0 | bandwidth | hybrid_compress_cooperative@cpu0.1/s4 | 5.479426 (s4) | 0.269965 | -0.230035 | +4.08% | 0.273971 | -0.504006 | no window at network assumption |
| weights / 40960 / 1024 / 0 | bandwidth | hybrid_compress_perread@cpu0.2/s1 | 21.678034 (s4) | 2.813026 | +2.313026 | +3.22% | 1.083902 | +1.229124 | survives screen |

**KV fill threshold is fragile:** C=40960, L=256 has only 0.088989 ms excess over the saved network assumption, with +2.42% matched paired-honest drift. The illustrative perturbation consumes that margin; this is not a corrected measurement.
At the same state/C, larger L=1024 has a measured gap of 2.407758 ms and 1.907758 ms excess over that assumption (survives screen).

## NVIDIA H100 80GB HBM3

- Source: [20261205T022817369070Z_H100-80GB-HBM3_h100_sharded14.json](../results/20261205T022817369070Z_H100-80GB-HBM3_h100_sharded14.json); run `20261205T022817369070Z_H100-80GB-HBM3_h100_sharded14`.
- SHA-256: `2c7b9829ecc7cfb131f57ea1a6799de87ce63ad08639f7cfd4d162fce43f52d8`.
- Saved commit `dc7972068157d4cca9eed04b239fc6470dce1e7d`; group `20261205T030103_H100_h100_overnight-full2-final`; full group audit **passes**, 14/14 shards.
- Long-chain cutoff from `config.partial_length`: L ≥ 256; saved assumed network uncertainty: 0.5 ms (not measured).

### Largest absolute paired-honest drift diagnostics

| selection | attack (layout/parameters) | state / C / L / R | paired honest ms | designated honest ms | drift | post-point SM / memory clocks | baseline post-point clocks |
|---|---|---|---:|---:|---:|---|---|
| largest overall | cpu_compute/s1 | weights / 8448 / 0 / 0 | 0.035893 | 0.020980 | +71.08% | 1980 MHz / 2619 MHz | 1980 MHz / 2619 MHz |
| largest overall | compress_bulk/s1 | weights / 8448 / 0 / 0 | 0.035755 | 0.020980 | +70.42% | 1980 MHz / 2619 MHz | 1980 MHz / 2619 MHz |
| largest overall | compress_cooperative/s4 | weights / 8448 / 0 / 0 | 0.035601 | 0.020980 | +69.69% | 1980 MHz / 2619 MHz | 1980 MHz / 2619 MHz |
| host overhead | cpu_compute/s1 | weights / 8448 / 0 / 0 | 0.035893 | 0.020980 | +71.08% | 1980 MHz / 2619 MHz | 1980 MHz / 2619 MHz |
| long unmasked | recompute/s1 | kv / 270336 / 256 / 0 | 6.682471 | 6.075520 | +9.99% | 1515 MHz / 2619 MHz | 1980 MHz / 2619 MHz |
| long unmasked | partial_comp_offload@host0.1/s1 | weights / 8448 / 256 / 0 | 0.253929 | 0.237130 | +7.08% | 1980 MHz / 2619 MHz | 1980 MHz / 2619 MHz |
| long masked | mask_regen_gpu_bulk/s4 | weights / 8448 / 256 / 1 | 0.240834 | 0.236349 | +1.90% | 1980 MHz / 2619 MHz | 1980 MHz / 2619 MHz |
| long masked | mask_cpu_compute/s1 | weights / 8448 / 256 / 1 | 0.240648 | 0.236349 | +1.82% | 1980 MHz / 2619 MHz | 1980 MHz / 2619 MHz |

### Unmasked long-chain sensitivity

| state / C / L / R | regime | strongest tested full cheat | honest edge ms (stride) | gap ms | gap − assumed network ms | matched stride-one drift | illustrative perturbation ms | illustrative remaining ms | screen |
|---|---|---|---:|---:|---:|---:|---:|---:|---|
| kv / 8448 / 256 / 0 | latency | compress_cooperative/s4 | 0.255219 (s4) | 0.108918 | -0.391082 | -0.24% | 0.012761 | -0.403843 | no window at network assumption |
| kv / 8448 / 1024 / 0 | latency | compress_cooperative/s4 | 0.852244 (s4) | 0.468685 | -0.031315 | +0.48% | 0.042612 | -0.073927 | no window at network assumption |
| kv / 270336 / 256 / 0 | bandwidth | compress_cooperative/s4 | 2.598654 (s4) | 1.425741 | +0.925741 | +0.10% | 0.129933 | +0.795808 | survives screen |
| kv / 270336 / 1024 / 0 | bandwidth | hybrid_compress_cooperative@cpu0.05/s4 | 10.137246 (s4) | 5.389879 | +4.889879 | +0.27% | 0.506862 | +4.383017 | survives screen |
| weights / 8448 / 256 / 0 | latency | compress_cooperative/s4 | 0.231077 (s4) | 0.118236 | -0.381764 | +5.03% | 0.011554 | -0.393318 | no window at network assumption |
| weights / 8448 / 1024 / 0 | latency | compress_cooperative/s4 | 0.834305 (s4) | 0.440635 | -0.059365 | +1.31% | 0.041715 | -0.101080 | no window at network assumption |
| weights / 270336 / 256 / 0 | bandwidth | compress_cooperative/s4 | 2.588956 (s4) | 1.370485 | +0.870485 | +0.27% | 0.129448 | +0.741037 | survives screen |
| weights / 270336 / 1024 / 0 | bandwidth | hybrid_compress_cooperative@cpu0.02/s4 | 10.239994 (s4) | 5.413763 | +4.913763 | +0.10% | 0.512000 | +4.401763 | survives screen |


## Reproduce

```sh
.venv/bin/python scripts/review_drift.py results/20261205T022901106322Z_Tesla-T4_t4_sharded14.json results/20261205T022817369070Z_H100-80GB-HBM3_h100_sharded14.json --sensitivity 0.05 --out docs/DRIFT_REVIEW.md
```
