# Can you fake a memory challenge?

A benchmark for the **memory-state challenge** that the Verifiable Compute Foundation (VCF) proposes for
checking what datacenter GPUs hold: the prover claims a GPU holds state *x* (model weights or a KV cache), the
verifier sends a nonce, and the prover must return *y = f(x, nonce)* before a deadline. *f* is a set of chains
of dependent random reads over *x*, intended to make offloading or compression costly.

We measure, on real model state, **how much GPU memory a cheater can free and how much extra response time that
costs**, and turn it into an **observed** deadline window per GPU, state type and challenge length.
Under the stated, deliberately cheater-friendly resource assumptions, measured attacks give
**upper bounds on the optimal attack cost**, not security lower bounds: a better cheater may be faster.
Bulk rows grant free eviction and require extra response-time VRAM; those costs are not certified physical
attack budgets.

**Results status:** the hand-over T4 run was interrupted with missing points despite an empty error list.
Repair and independent H100 validation are in progress; see [docs/MORNING.md](docs/MORNING.md).
Do not use the historical window estimates as a deployment guarantee.

<!-- RESULTS:HEADLINE -->
<!-- /RESULTS:HEADLINE -->

## What is measured, in five minutes

| | |
|---|---|
| **Challenge f** | C parallel chains × L dependent reads of a 64-byte line chosen by a hash; `y` = XOR of the chains' final hashes. Spec: [neumann/ref.py](neumann/ref.py) (NumPy). One CUDA/C++ source, [neumann/kernels.cu](neumann/kernels.cu), is compiled by NVRTC for the GPU and by the host compiler for the CPU. Reference agreement is checked before timing; GPU tests require a GPU. |
| **State** | Real model state in its native bytes (bf16 stays bf16, also on a T4): the **KV cache** from running wikitext-2 through Qwen2.5, and the **weights** of the same model. Never synthetic, tiled or re-encoded. Sizes are far above the GPU's L2 cache. |
| **Response time** | Host wall clock, from having the nonce to having *y* in host memory: launch, kernel, 8-byte copy. The same clock for every method. |
| **Honest prover** | One kernel, the whole chain in registers, L2-only loads, no per-step launches, in two thread layouts: one thread per chain, and four lanes per chain that fetch each 64-byte line as one coalesced request. At every point the faster layout is the honest baseline. Its fixed overhead (L = 0) is reported. It is compared with a random-read calibration kernel. |
| **Cheaters** | Offload (naive per-step round trip, zero-copy host reads, bulk swap-in, CPU computes *f*), compression (scalar/cooperative per-read decode, zero-prefix wrapper, bulk decode), CPU+GPU hybrids, partial cheating, KV recompute; masked-state CPU/offload and CPU/GPU bulk or per-read regeneration. Every cheater must return exactly the honest *y*. |
| **Window** | Deadline *D* (compute time) with honest p99 ≤ *D* < fastest tested full cheat p5. Below 100 honest samples, use p95 and label it. The verifier adds the round trip; any error in it is time a cheater can use, so we report the gap against assumed 0, 0.05 and 0.5 ms of network uncertainty. |

<!-- RESULTS:PLOTS -->
<!-- /RESULTS:PLOTS -->

## The challenge

For chain *c* (0 ≤ *c* < C), with the state viewed as *n* lines of 8 little-endian u64 words:

```
h = fmix64(nonce ^ fmix64((c + 1) * 0x9E3779B97F4A7C15))
repeat L times:
    i = (h * n) >> 64                       # high half of the 128-bit product: uniform line index
    for each word w of line i: h = fmix64(h ^ w)
y = XOR over all chains of h
```

`fmix64` is the MurmurHash3 finalizer: integer-only, so it is bit-identical on any CPU and GPU. Every byte of a
line affects `h`, so a cheater must produce the exact bytes. The chain count C sets the regime:

- **bandwidth regime**: C = SMs × max threads per SM, enough chains to fill every hardware thread slot;
- **latency regime**: C = SMs × max warps per SM, so each chain can get its own warp.

These are workload labels, not a proof of the active bottleneck; the hash also performs integer work.

### Masked state (PRD addendum v2)

VCF's defence against compression stores the state XORed with a pseudorandom mask from a seed. 32-bit word *g*
gets `m = mix32(g ^ seed)`, then `m = mix32(m ^ r)` for r = 1 … R−1. mix32 is the MurmurHash3 32-bit finalizer;
the addendum names mix32 without defining it, so that is our choice. The honest prover holds the masked bytes
and runs the same kernel. A cheater who knows the seed can keep the *raw* state compressed:
- `mask_regen_bulk` (as specified): raw state zstd-1 in 4 KB blocks in CPU RAM; on challenge decompress, copy,
  regenerate the mask and XOR, then run *f*. The four parts are timed separately.
- `mask_regen_perread` (our addition, the smart version): raw state compressed on the GPU with our bf16 codec;
  each read decodes one line and regenerates the mask only for the 16 words it touches.
- `mask_regen_cooperative`: four lanes share decoding and regeneration, using the same cooperative hash path
  as honest. Independent mask words are advanced together; generation and streaming kernels get the same
  optimisation.
- `mask_regen_gpu_bulk`: keep compressed raw state on GPU; decode all, mask and challenge using a full scratch
  buffer. This needs extra VRAM while answering.
- **Already-masked host state:** CPU computation and zero-copy reads can retain masked bytes in host RAM
  before the nonce. These attacks pay no challenge-time regeneration cost, regardless of R.

`mask_throughput` measures how fast the GPU can generate the mask for the whole state, against the GPU's
theoretical memory bandwidth (the rate an honest inference workload would have to unmask at).
The printed mask screen assumes zero network uncertainty: the assumed round trip cancels on both sides.
Per-point `analysis.windows` also tests the stated uncertainty margins. Passing the mask screen is not a
deployment guarantee.

## Why the comparison is fair

- **Same answer.** Before a method is timed, three nonces must give the honest *y*. During timing, every
  cheater run is paired with an honest run on the same fresh nonce: *y* is compared and both are timed, in
  alternating order.
- **Extra time** = cheater median − median of the fastest honest layout at the same point (honest timed back to
  back). The paired per-nonce difference is reported next to it. We do not use it as the main number because on
  a T4 the paired honest run depends on what ran just before it (clock and power management); the results file
  reports how far paired honest runs drift (`analysis.honest_drift`).
- **Same optimisation level.** Honest, zero-copy, partial and per-read compressed cheats run the *same* kernel
  template, differing only in how a line is fetched. Honest, zero-copy and partial offload each get the four-lane
  line fetch; for zero-copy it turns four 16-byte PCIe reads per line into one 64-byte request. Launch configuration
  is one rule for every method (blocks shrink until every SM has work). The CPU cheat interleaves 32 chains per
  thread with prefetch. The hybrid cheat autotunes its CPU share per point.
- **Same GPU state.** Every timed run, honest or cheater, starts right after at least 20 ms of untimed honest GPU
   work. This mitigates clock changes after a cheat leaves the GPU idle (host compute, per-step round trips),
   but does not guarantee identical clocks or remove cross-GPU variation.
- **Sampling policy.** Warmup by count and by time. The full profiles request 200 timed runs for honest and up
   to 30 for cheaters (time caps can reduce these; minimum 5). Each uses a fresh 64-bit nonce from `secrets`.
   Actual counts are saved. Tail percentiles from small samples are descriptive estimates, not certified
   false-accept/reject rates.
- **Recorded environment.** GPU, driver, CUDA runtime, CuPy, torch, transformers, CPU, thread count, git commit,
  kernel register counts, and GPU clocks and temperature after every point go into every results file.
- **Favourable to the cheater where we had to choose.** Bulk methods get a preallocated destination buffer, so
  evicting secret work is not timed. Host RAM is free for the cheater.
- **No made-up numbers.** Every number below is generated from a file in [results/](results/) by
  `python -m neumann.report results/<run>.json --markdown`. Anything that failed or was skipped is listed with
  its reason.

### How to read the answer

A positive gap separates the selected honest layout from the **tested full cheats** at that point, using
the reported quantiles. “Full” means no fraction is retained as raw honest state; compression can free only
part of the memory and still count as a full cheat. Partial-cheat budgets answer a different question:
how much memory can be freed while a cheat's p95 fits within a deadline plus stated slack/uncertainty?
The strongest tested cheat, not the naive implementation, sets the full-cheat edge.

<details>
<summary>Generated audit tables: state, codecs, every method, partial budgets, mask, calibration</summary>

<!-- RESULTS:TABLES -->
<!-- /RESULTS:TABLES -->

</details>

## Limits

- **Results hold for the GPU we measured.** A faster chip answers faster, and a verifier cannot tell. Every table
  states the hardware it assumes. On Grace systems (GH200, GB200), CPU memory sits on a 900 GB/s NVLink-C2C link
  instead of PCIe, which makes offloading much cheaper. We did not measure that and do not extrapolate to it.
- **Network latency is an assumption** (0.5 ms same-site round trip), not a measurement. We report windows for
  0, 0.05 and 0.5 ms of uncertainty.
- **Our cheaters are simple.** Untried ideas that could be faster:
  - posted-write chain migration to the host;
  - NUMA-pinned host buffers and huge pages for host memory;
  - a variable-length entropy codec (the table shows the exponent-entropy bound next to what our
    random-access codec reaches);
  - KV recompute from hidden states checkpointed every k layers.
- **Host-side overhead** (Python/CuPy launch plus an 8-byte copy) is part of every response time. It is the same
  for every GPU method and shown as the L = 0 row. A persistent-kernel prover could shave it, and so could a
   cheater.
- **Sharded runs use different physical GPUs.** Every cheater is paired with honest on the same device and
  nonce, but the headline window uses the designated honest shard and may cross devices. UUIDs, per-shard
   configuration and drift diagnostics are retained. Small positive gaps are not robust hardware guarantees.
- **Host resources matter too.** CPU and offload results depend on the host CPU, worker count, NUMA placement
  and PCIe topology. They are observations of the saved configuration, not a guarantee about every host paired
  with that GPU. The T4 and H100 profiles also use different model/state sizes; their timings are not a
  controlled GPU-only speedup comparison.
- **Memory freed is a logical state budget**, not the process's observed VRAM usage: the harness also keeps
  the honest copy for checking. Bulk cheats need additional challenge-time VRAM, reported separately, and
  their eviction cost is not timed. Host RAM and CPU work are free resources in this threat model.
- **Out of scope** (PRD and addendum §F): cryptographic commitments, real networking, multi-GPU, matrix
  multiplications inside *f*, per-chip mask keys and the "twin GPU" cheat (replicated weights read from a peer
  GPU), detecting faster-than-assumed hardware, and hardware trust between jurisdictions.
- The mask word index wraps at 2³² words, so the mask repeats every 16 GiB of state. Our largest state is below
  that.

## Run it

```bash
python -m neumann.bench --profile cpu            # laptop, tiny state; checks the pipeline, timings meaningless
python -m pytest tests/                          # reference vs compiled kernels (GPU tests run if CuPy finds a GPU)
modal app list                                  # avoid duplicate runs
modal run --detach modal_app.py::sweep --quick --no-latest
modal run --detach modal_app.py::sweep --tag full
modal run --detach modal_app.py::sweep --gpu H100 --profile h100 --memory 196608 --cpu 16 --no-latest
modal run modal_app.py::pull --group <group> --no-latest
python -m neumann.audit results/shards/<group>/*.json  # discovers the launch manifest
python -m neumann.report results/latest.json     # plots + summary; --markdown prints the tables, --readme fills README.md
```

Colab: open [colab.ipynb](colab.ipynb) on a T4 runtime.
Quick results validate code paths, not headline performance. Run the CPU tests and CPU benchmark before
GPU quick validation, and only then run full-size measurements. Use `--only <shard,...>` for repairs.
Only complete, compatible, eligible full T4 sweeps auto-update `latest.json`; partial, legacy, restricted,
quick and H100 groups do not. Detailed review: [docs/FAIRNESS.md](docs/FAIRNESS.md).

## Results format

`results/<run_id>.json` and `results/latest.json` (same shape, schema version 2) hold `env`, `config`, `states`,
`compression`, `correctness`, `records`, `skipped`, `errors` and `analysis`. Every record has the same keys
(listed in `record_keys`), with `null` where a key does not apply:

`method, family, variant, state_kind, model, gpu, backend, item_bytes, state_bytes, chains, chain_length, stride,
honest_fraction, mask_rounds, mask_throughput_GBps, mask_vs_hbm, timing_ms{median, p5, p95, p1, p99, mean, min,
max, n}, y_matches_honest, gpu_mem_freed_bytes, gpu_mem_freed_fraction, notes`

New runs also retain raw timed `samples` (nonces, answers, response and paired timings), source-state SHA-256,
mask seed, completion state and a persisted sweep manifest. Audits reproduce saved response quantiles from
the raw samples and check the complete planned shard set. Historical files lacking these fields remain
explicitly legacy/unknown; they are not silently certified complete.

## Layout

```
neumann/kernels.cu  challenge f, mask, state readers (raw, split, compressed, masked), CUDA kernels + CPU entry points
neumann/ref.py      NumPy reference (the spec)
neumann/codec.py    lossless bf16 random-access codec + compression-ratio report
neumann/backend.py  GPU (CuPy/NVRTC) and CPU (ctypes) backends
neumann/state.py    real KV cache and weights as native bytes
neumann/methods.py  honest prover and every cheater
neumann/bench.py    correctness, then timing; writes results JSON
neumann/report.py   window analysis, mask window, plots, README tables
modal_app.py        Modal runner (T4 / H100); colab.ipynb: Colab runner
docs/               PRD, addendum, build plan
```

References: Petrie, *Research Priorities for AI Compute Verification* (FLI, 2026). VCF, forthcoming (personal
communication).
