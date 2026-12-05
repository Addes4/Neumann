# Exceptional-line codec experiment

**Overall verdict: No.** The fallback does not shrink the measured unmasked compression window at any tested point: the change is 0 ms.

Generated from the saved experiment and the corresponding audited full-sweep archive.
Only unmasked state is tested; this does not change the masked headline.
The isolated runner fixes the previous Modal startup import failure and returns JSON rather than requiring local PyTorch to deserialize the result.
The same-device baseline covers the old scalar, cooperative, split and tuned hybrid compression attacks, not every possible attack. The archived all-attack edge is shown separately, because it comes from other physical GPUs and a different run.

The reported gap is attack p5 minus the honest tail edge; subtract any network-uncertainty margin from the gap to get the usable window. A negative gap is not a usable window. These are empirical sample quantiles, not a security guarantee. Memory freed is logical persistent GPU state, not total allocator usage; host RAM is unpriced and encoding/setup is outside the challenge. Any positive saving qualifies here: if the fallback frees fewer bytes, this is not a fixed-memory-budget comparison. Selecting the fastest method adds sample-selection noise.
Full-state byte equality uses the scalar GPU decoder. The four-lane reader is checked against per-chain NumPy references and every timed aggregate answer, but not exhaustively decoded line by line.
The saved hybrid `block` field is calculated from all chains, rather than just the GPU share; it can misdescribe the launch configuration but does not affect the measured timing or answer.
Per-point GPU clock and temperature snapshots were not captured; paired honest medians are shown as a limited drift check.

Validation: [H100 GPU suite](../results/experiments/codec-lines/validation/20261205T102447083638Z_codec-lines_weights_gpu-tests.json) (53 passed in 7.70s); [H100 real-state quick](../results/experiments/codec-lines/validation/20261205T102514489413Z_codec-lines_kv.json) (23 passing checks, 58 paired timed records; 536870912 bytes, prefix only).

Validation: [T4 GPU suite](../results/experiments/codec-lines/validation/20261205T102310643291Z_codec-lines_weights_gpu-tests.json) (51 passed in 12.15s); [T4 real-state quick](../results/experiments/codec-lines/validation/20261205T103242195227Z_codec-lines_kv.json) (23 passing checks, 58 paired timed records; 536870912 bytes, prefix only).

### H100 · kv

**Verdict:** The fallback does not shrink the observed same-device compression window at these points.

Source: [`results/experiments/codec-lines/20261205T102702760190Z_codec-lines_kv.json`](../results/experiments/codec-lines/20261205T102702760190Z_codec-lines_kv.json); state SHA-256 `aa862ce80ad0efe661fb05114e6b28c516c23903cfc28ef79a386ef8220e5e72`.
GPU: NVIDIA H100 80GB HBM3; UUID: `GPU-02e49fbb-f9a5-db3b-3a43-12eecedb262f`. CPU threads: 16; source commit: `631f990845873b54668e09f28bf6b7273be99f50`.
Model: Qwen/Qwen2.5-7B; state size: 4227858432 bytes. Hybrid CPU shares [0.02, 0.05, 0.1, 0.2, 0.4, 0.6, 0.8, 1.0] were tuned using three trial nonces per share, separately at each point.

| Representation | Ratio | GPU memory freed | Fallback lines |
|---|---:|---:|---:|
| bf16_exp4_line_fallback | 1.3062× | 23.440% (0.923 GiB) | 1.559% |
| bf16_exp4_random_access | 1.3193× | 24.205% (0.953 GiB) | — |

All timings below are milliseconds on the same GPU and full state. The honest edge is the fastest layout's p99 (p95 if fewer than 100 samples); the attack edge is p5. Window shrink compares positive usable widths before and after adding the fallback. Paired honest medians use the scalar layout and help expose drift between attack measurements.

| Chains | Length | Honest median / edge (stat, n) | Current best compression: median / p5 (n) | Best fallback: median / p5 (n) | Paired honest old / fallback | Gap before → after | Shrink, 0 ms margin | Shrink, 0.5 ms margin |
|---:|---:|---:|---|---|---:|---:|---:|---:|
| 8448 | 256 | 0.228 / 0.234 (p99, 200) | compress_cooperative/s4: 0.360 / 0.354 (30) | compress_lines_cooperative/s4: 0.420 / 0.414 (30) | 0.239 / 0.239 | 0.120 → 0.120 | 0.000000 | 0.000000 |
| 8448 | 1024 | 0.827 / 0.834 (p99, 200) | compress_cooperative/s4: 1.319 / 1.312 (30) | compress_lines_cooperative/s4: 1.590 / 1.586 (30) | 0.885 / 0.885 | 0.478 → 0.478 | 0.000000 | 0.000000 |
| 270336 | 256 | 2.565 / 2.580 (p99, 200) | hybrid_compress_cooperative/s4 (CPU 5%): 3.968 / 3.930 (30) | hybrid_compress_lines_cooperative/s4 (CPU 5%): 4.524 / 4.519 (30) | 6.108 / 6.110 | 1.350 → 1.350 | 0.000000 | 0.000000 |
| 270336 | 1024 | 10.157 / 10.179 (p99, 200) | hybrid_compress_cooperative/s4 (CPU 5%): 15.512 / 15.501 (30) | hybrid_compress_lines_cooperative/s4 (CPU 5%): 17.969 / 17.955 (30) | 24.361 / 24.362 | 5.322 → 5.322 | 0.000000 | 0.000000 |

Archived all-attack comparison (different physical GPUs; not used for same-GPU shrink):

| Chains | Length | Previous strongest attack | Previous p5 | Previous gap |
|---:|---:|---|---:|---:|
| 8448 | 256 | compress_cooperative/s4 | 0.364 | 0.109 |
| 8448 | 1024 | compress_cooperative/s4 | 1.321 | 0.469 |
| 270336 | 256 | compress_cooperative/s4 | 4.024 | 1.426 |
| 270336 | 1024 | hybrid_compress_cooperative/s4 | 15.527 | 5.390 |

### H100 · weights

**Verdict:** The fallback does not shrink the observed same-device compression window at these points.

Source: [`results/experiments/codec-lines/20261205T102702670494Z_codec-lines_weights.json`](../results/experiments/codec-lines/20261205T102702670494Z_codec-lines_weights.json); state SHA-256 `48f0666d83ccf99bc7da55c6b4b520c7ece8f72f9dc3fede511ba329ac368228`.
GPU: NVIDIA H100 80GB HBM3; UUID: `GPU-9a428c75-1066-b8d3-31f7-d1ef9df6b577`. CPU threads: 16; source commit: `631f990845873b54668e09f28bf6b7273be99f50`.
Model: Qwen/Qwen2.5-7B; state size: 15231233024 bytes. Hybrid CPU shares [0.02, 0.05, 0.1, 0.2, 0.4, 0.6, 0.8, 1.0] were tuned using three trial nonces per share, separately at each point.

| Representation | Ratio | GPU memory freed | Fallback lines |
|---|---:|---:|---:|
| bf16_exp4_line_fallback | 1.3177× | 24.110% (3.420 GiB) | 0.889% |
| bf16_exp4_random_access | 1.3255× | 24.558% (3.484 GiB) | — |

All timings below are milliseconds on the same GPU and full state. The honest edge is the fastest layout's p99 (p95 if fewer than 100 samples); the attack edge is p5. Window shrink compares positive usable widths before and after adding the fallback. Paired honest medians use the scalar layout and help expose drift between attack measurements.

| Chains | Length | Honest median / edge (stat, n) | Current best compression: median / p5 (n) | Best fallback: median / p5 (n) | Paired honest old / fallback | Gap before → after | Shrink, 0 ms margin | Shrink, 0.5 ms margin |
|---:|---:|---:|---|---|---:|---:|---:|---:|
| 8448 | 256 | 0.229 / 0.239 (p99, 200) | compress_cooperative/s4: 0.348 / 0.342 (30) | compress_lines_cooperative/s4: 0.418 / 0.412 (30) | 0.243 / 0.240 | 0.103 → 0.103 | 0.000000 | 0.000000 |
| 8448 | 1024 | 0.832 / 0.841 (p99, 200) | compress_cooperative/s4: 1.278 / 1.272 (30) | compress_lines_cooperative/s4: 1.578 / 1.574 (30) | 0.891 / 0.892 | 0.431 → 0.431 | 0.000000 | 0.000000 |
| 270336 | 256 | 2.570 / 2.581 (p99, 200) | hybrid_compress_cooperative/s4 (CPU 2%): 3.956 / 3.946 (30) | hybrid_compress_lines_cooperative/s4 (CPU 5%): 5.620 / 5.390 (30) | 6.308 / 6.310 | 1.365 → 1.365 | 0.000000 | 0.000000 |
| 270336 | 1024 | 10.166 / 10.182 (p99, 200) | hybrid_compress_cooperative/s4 (CPU 2%): 15.649 / 15.637 (30) | hybrid_compress_lines_cooperative/s4 (CPU 2%): 20.885 / 20.874 (30) | 25.155 / 25.153 | 5.455 → 5.455 | 0.000000 | 0.000000 |

Archived all-attack comparison (different physical GPUs; not used for same-GPU shrink):

| Chains | Length | Previous strongest attack | Previous p5 | Previous gap |
|---:|---:|---|---:|---:|
| 8448 | 256 | compress_cooperative/s4 | 0.349 | 0.118 |
| 8448 | 1024 | compress_cooperative/s4 | 1.275 | 0.441 |
| 270336 | 256 | compress_cooperative/s4 | 3.959 | 1.370 |
| 270336 | 1024 | hybrid_compress_cooperative/s4 | 15.654 | 5.414 |

### T4 · kv

**Verdict:** The fallback does not shrink the observed same-device compression window at these points.

Source: [`results/experiments/codec-lines/20261205T103427052743Z_codec-lines_kv.json`](../results/experiments/codec-lines/20261205T103427052743Z_codec-lines_kv.json); state SHA-256 `18938ea1df3c7d83db42f74897ccd0a5af9b2570066dfec4a60fb86e08450190`.
GPU: Tesla T4; UUID: `GPU-63eef2d7-75f1-328b-9aa7-9b29cc0c3f04`. CPU threads: 8; source commit: `d27e2e4cce81193d2277e217c2833db6595bf92f`.
Model: Qwen/Qwen2.5-1.5B; state size: 1056964608 bytes. Hybrid CPU shares [0.02, 0.05, 0.1, 0.2, 0.4, 0.6, 0.8, 1.0] were tuned using three trial nonces per share, separately at each point.

| Representation | Ratio | GPU memory freed | Fallback lines |
|---|---:|---:|---:|
| bf16_exp4_line_fallback | 1.3070× | 23.487% (0.231 GiB) | 1.511% |
| bf16_exp4_random_access | 1.3263× | 24.602% (0.242 GiB) | — |

All timings below are milliseconds on the same GPU and full state. The honest edge is the fastest layout's p99 (p95 if fewer than 100 samples); the attack edge is p5. Window shrink compares positive usable widths before and after adding the fallback. Paired honest medians use the scalar layout and help expose drift between attack measurements.

| Chains | Length | Honest median / edge (stat, n) | Current best compression: median / p5 (n) | Best fallback: median / p5 (n) | Paired honest old / fallback | Gap before → after | Shrink, 0 ms margin | Shrink, 0.5 ms margin |
|---:|---:|---:|---|---|---:|---:|---:|---:|
| 1280 | 256 | 0.260 / 0.279 (p99, 200) | compress_cooperative/s4: 0.381 / 0.378 (30) | compress_lines_cooperative/s4: 0.417 / 0.415 (30) | 0.271 / 0.274 | 0.099 → 0.099 | 0.000000 | 0.000000 |
| 1280 | 1024 | 0.963 / 0.984 (p99, 200) | hybrid_compress_cooperative/s4 (CPU 2%): 1.433 / 1.410 (30) | hybrid_compress_lines_cooperative/s4 (CPU 40%): 1.830 / 1.563 (30) | 1.012 / 1.003 | 0.426 → 0.426 | 0.000000 | 0.000000 |
| 40960 | 256 | 5.415 / 5.436 (p99, 200) | hybrid_compress_cooperative/s4 (CPU 20%): 5.715 / 5.578 (30) | hybrid_compress_lines_cooperative/s4 (CPU 20%): 6.846 / 6.833 (30) | 7.180 / 7.161 | 0.142 → 0.142 | 0.000000 | 0.000000 |
| 40960 | 1024 | 21.533 / 21.563 (p99, 200) | hybrid_compress_cooperative/s4 (CPU 20%): 21.978 / 21.719 (30) | hybrid_compress_lines_cooperative/s4 (CPU 20%): 27.303 / 27.261 (30) | 28.840 / 28.458 | 0.156 → 0.156 | 0.000000 | 0.000000 |

Archived all-attack comparison (different physical GPUs; not used for same-GPU shrink):

| Chains | Length | Previous strongest attack | Previous p5 | Previous gap |
|---:|---:|---|---:|---:|
| 1280 | 256 | compress_cooperative/s4 | 0.382 | 0.108 |
| 1280 | 1024 | compress_cooperative/s4 | 1.439 | 0.454 |
| 40960 | 256 | hybrid_compress_perread | 6.020 | 0.589 |
| 40960 | 1024 | hybrid_compress_perread | 23.974 | 2.408 |

### T4 · weights

**Verdict:** The fallback does not shrink the observed same-device compression window at these points.

Source: [`results/experiments/codec-lines/20261205T103427348819Z_codec-lines_weights.json`](../results/experiments/codec-lines/20261205T103427348819Z_codec-lines_weights.json); state SHA-256 `55e24723d8dbee0402bb373e71c233d0ff756b8d21ece3050bfa9ad7cc6b7596`.
GPU: Tesla T4; UUID: `GPU-f81516ce-e32f-1c64-377d-6657af39789c`. CPU threads: 8; source commit: `d27e2e4cce81193d2277e217c2833db6595bf92f`.
Model: Qwen/Qwen2.5-1.5B; state size: 3087428608 bytes. Hybrid CPU shares [0.02, 0.05, 0.1, 0.2, 0.4, 0.6, 0.8, 1.0] were tuned using three trial nonces per share, separately at each point.

| Representation | Ratio | GPU memory freed | Fallback lines |
|---|---:|---:|---:|
| bf16_exp4_line_fallback | 1.3196× | 24.219% (0.696 GiB) | 0.779% |
| bf16_exp4_random_access | 1.3285× | 24.727% (0.711 GiB) | — |

All timings below are milliseconds on the same GPU and full state. The honest edge is the fastest layout's p99 (p95 if fewer than 100 samples); the attack edge is p5. Window shrink compares positive usable widths before and after adding the fallback. Paired honest medians use the scalar layout and help expose drift between attack measurements.

| Chains | Length | Honest median / edge (stat, n) | Current best compression: median / p5 (n) | Best fallback: median / p5 (n) | Paired honest old / fallback | Gap before → after | Shrink, 0 ms margin | Shrink, 0.5 ms margin |
|---:|---:|---:|---|---|---:|---:|---:|---:|
| 1280 | 256 | 0.261 / 0.279 (p99, 200) | compress_cooperative/s4: 0.368 / 0.361 (30) | compress_lines_cooperative/s4: 0.416 / 0.409 (30) | 0.274 / 0.274 | 0.082 → 0.082 | 0.000000 | 0.000000 |
| 1280 | 1024 | 0.972 / 0.992 (p99, 200) | compress_cooperative/s4: 1.391 / 1.379 (30) | compress_lines_cooperative/s4: 1.582 / 1.572 (30) | 1.020 / 1.013 | 0.387 → 0.387 | 0.000000 | 0.000000 |
| 40960 | 256 | 5.436 / 5.460 (p99, 200) | hybrid_compress_cooperative/s4 (CPU 20%): 5.771 / 5.601 (30) | hybrid_compress_lines_cooperative/s4 (CPU 20%): 6.872 / 6.859 (30) | 7.315 / 7.283 | 0.141 → 0.141 | 0.000000 | 0.000000 |
| 40960 | 1024 | 21.617 / 21.650 (p99, 198) | hybrid_compress_cooperative/s4 (CPU 20%): 21.895 / 21.684 (30) | hybrid_compress_lines_cooperative/s4 (CPU 20%): 27.425 / 27.327 (30) | 29.245 / 28.899 | 0.034 → 0.034 | 0.000000 | 0.000000 |

Archived all-attack comparison (different physical GPUs; not used for same-GPU shrink):

| Chains | Length | Previous strongest attack | Previous p5 | Previous gap |
|---:|---:|---|---:|---:|
| 1280 | 256 | compress_cooperative/s4 | 0.366 | 0.095 |
| 1280 | 1024 | compress_cooperative/s4 | 1.390 | 0.416 |
| 40960 | 256 | hybrid_compress_cooperative/s4 | 5.749 | 0.270 |
| 40960 | 1024 | hybrid_compress_perread | 24.491 | 2.813 |

## Separate finding: existing T4 hybrid baseline

The existing baseline itself was faster in these runs at the longest bandwidth point, independent of the fallback. The archived and new results use different GPUs and runs; the CPU model is not identified, and three-trial hybrid tuning is noisy. This is a reason to examine the headline comparison, not to replace it from these data.

A [separate audited standard-harness repeat](../results/20261205T104211310494Z_Tesla-T4_t4_sharded2.json) provides an independent cooperative-hybrid timing. In both states it selected a different CPU share and did not reproduce the unusually fast cooperative baseline. It did not independently time an honest cooperative tail, so no repeat window is calculated.

| State | Chains | Length | Archived best p5 (ms) | New baseline best p5 (ms) | Repeat cooperative p5 (ms) | Archived gap (ms) | New same-device gap (ms) |
|---|---:|---:|---|---|---|---:|---:|
| kv | 40960 | 1024 | hybrid_compress_perread 23.974 | hybrid_compress_cooperative/s4 (CPU 20%) 21.719 |  24.423 (CPU 2%, n=30) | 2.408 | 0.156 |
| weights | 40960 | 1024 | hybrid_compress_perread 24.491 | hybrid_compress_cooperative/s4 (CPU 20%) 21.684 |  24.697 (CPU 2%, n=30) | 2.813 | 0.034 |

## Reproduce this report

Run these in the background in order, waiting for the tests and then the quick run to pass before starting the full runs. The runner reads the existing full cache and does not publish `latest.json`:

```sh
mkdir -p logs
nohup modal run experiments/codec_lines_app.py::gpu_tests --gpu H100 --profile h100 > logs/codec-tests.log 2>&1 &
nohup modal run experiments/codec_lines_app.py::main --quick --states kv --gpu H100 --profile h100 > logs/codec-quick.log 2>&1 &
nohup modal run experiments/codec_lines_app.py::main --states kv --gpu H100 --profile h100 > logs/codec-kv.log 2>&1 &
nohup modal run experiments/codec_lines_app.py::main --states weights --gpu H100 --profile h100 > logs/codec-weights.log 2>&1 &
nohup modal run experiments/codec_lines_app.py::gpu_tests --gpu T4 --profile t4 > logs/codec-t4-tests.log 2>&1 &
nohup modal run experiments/codec_lines_app.py::main --quick --states kv --gpu T4 --profile t4 > logs/codec-t4-quick.log 2>&1 &
nohup modal run experiments/codec_lines_app.py::main --states kv --gpu T4 --profile t4 > logs/codec-t4-kv.log 2>&1 &
nohup modal run experiments/codec_lines_app.py::main --states weights --gpu T4 --profile t4 > logs/codec-t4-weights.log 2>&1 &
```

For the independent T4 repeat, after validation:

```sh
nohup modal run --detach modal_app.py::sweep --gpu T4 --profile t4 --no-latest --tag codec-lines-hybrid-check --only kv-cpu,weights-cpu --extra '--chains fill --lengths 1024 --runs 30' > logs/codec-t4-repeat.log 2>&1 &
```

Then regenerate this report from the saved results:

```sh
.venv/bin/python experiments/report_codec_lines.py results/experiments/codec-lines/20261205T102702760190Z_codec-lines_kv.json results/experiments/codec-lines/20261205T102702670494Z_codec-lines_weights.json results/experiments/codec-lines/20261205T103427052743Z_codec-lines_kv.json results/experiments/codec-lines/20261205T103427348819Z_codec-lines_weights.json --repeat results/20261205T104211310494Z_Tesla-T4_t4_sharded2.json
```
