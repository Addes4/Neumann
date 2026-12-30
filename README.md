> **Authors**: Amir Razavi, Simon Warne, Omer Amir and Adrian Sohrabi.

# Can you fake a memory challenge?

## Start here

Team Neumann · Norrsken Fixathon 2026 · AI Safety Track 1 (VCF). Deck: https://docs.google.com/presentation/d/1XkTmBzyWEAMh0Y6f_H10HcY7RYoKDl0YTIg9eI3MOOI/edit?usp=sharing

Adrian Sohrabi - Omer Amir - Simon Warne - Amir Razavi

If countries limit AI, someone must check what GPUs hold without entering the datacentre. VCF's memory challenge is
the leading idea, and we attacked it on real GPUs.

<!-- START:HERE (tests/test_start_here.py checks each number against the saved results) -->
| Attack | What we found | Report |
|---|---|---|
| **Compression** | Caught: frees 24% but answers 1.5× too slowly (H100, large challenges). | [H100 results](docs/H100.md) |
| **Masking** | Holds: rebuilding the mask on the fly is 1.8× too slow (H100, large challenges); a cryptographic mask is also affordable, since ChaCha8 generates it at 125% of H100 peak memory bandwidth. | [Mask speed](docs/crypto-mask-report.md), [H100 results](docs/H100.md) |
| **Host-RAM offload** | About 1–3% of the state hides on 10 GPUs (6 H100, 2 H200, 2 B200) at deadline + 0.05 ms; up to ~9% on one B200 whose slow honest tail loosened its deadline. | [Masked partial offload](docs/masked-partial-report.md) |
| **Neighbour GPU over NVLink** | Both GPUs challenged at once, large challenges, D_int + 0.05 ms: H100 8–10%, H200 ~20%, B200 ~1% of GPU 0's state is still read from the neighbour in time. This is a timing result: the lending GPU kept its own copy plus the borrowed slice, so it needs spare memory (or the same state as GPU 0). | [Peer-GPU partial offload](docs/peer-partial-report.md) |
| **Own mask per GPU** | Giving each GPU its own mask shrinks the neighbour share to 0.7% (H100) and 0.9% (H200) at D_int + 0.05 ms (below the smallest tested share, 1%), both GPUs challenged at once, bandwidth regime, one tested pair each; short challenges still leak about 2%, and a loose deadline leaks far more. | [Per-GPU mask](docs/peer-remask-report.md) |
| **What it means** | Challenge every GPU at once, give each GPU its own mask, keep the deadline tight; certify each machine's remaining measured tolerance, including its neighbours, and spot-check above it. | [What this means for VCF](#what-this-means-for-vcf) |
<!-- /START:HERE -->

## The challenge

If labs or countries agree to limit AI compute, someone has to check what datacenter GPUs actually hold, ideally
without inspectors on site. The Verifiable Compute Foundation (VCF) proposes a remote **memory-state challenge**:

1. The prover claims a GPU holds some state *x* in fast memory (model weights or a KV cache).
2. The verifier sends a random nonce.
3. The prover must return *y = f(x, nonce)* before a short deadline.
4. *f* walks many chains of dependent random reads over *x*, so it is only fast if *x* really sits in GPU memory.

The open question: can a cheater keep *x* somewhere cheaper, or compressed, free the GPU memory for secret work, and still answer in time?

**This repository is an open benchmark that attacks the challenge on real model state and real GPUs.** It implements
*f*, a fast honest prover and every cheat we could build (offload to host RAM, compression, CPU+GPU hybrids, partial
offload, recompute, mask regeneration). Every cheat must return the honest *y* exactly. It measures how much GPU memory
each cheat frees and how much response time that costs, on Tesla T4 and H100 sweeps plus a partial-offload study on 10
separate H100, H200 and B200 GPUs, and turns the timings into a deadline window and a design rule.

## Key findings

All numbers below are generated from saved result files by `python -m scripts.key_findings --readme README.md`.

<!-- KEY:FINDINGS -->
1. **Moving or compressing the whole state gets caught.**
   - H100, L = 1024: the fastest full cheat's p5 is 1.53–1.55x the honest p99 (gap 0.44–5.41 ms; fastest: compress_cooperative/s4, hybrid_compress_cooperative/s4; [H100 sweep](results/20261205T022817369070Z_H100-80GB-HBM3_h100_sharded14.json)).
   - Tesla T4, L = 1024: the fastest full cheat's p5 is 1.11–1.46x the honest p99 (gap 0.42–2.81 ms; fastest: compress_cooperative/s4, hybrid_compress_perread; [Tesla T4 sweep](results/20261205T022901106322Z_Tesla-T4_t4_sharded14.json)).
2. **The mask makes compression useless.** General-purpose codecs compress masked state at most 1.0000x on H100. Cost to the honest prover (L = 256): challenges take ≤0.01% of GPU time; the R=1 mask keeps up with memory bandwidth (≥2.0x).
3. **A small slice can hide in host RAM, and the machine sets how much.** Largest share of the state a cheater can keep in host RAM while its p95 still meets the deadline (D = honest p99 on the same GPU), over every state, regime and mask setting ([analysis](results/analysis/20261205_masked-partial-replicates.json)):
   - H100 (6 GPUs): 0.8%–3.2% at D + 0.05 ms; 1.1%–8.3% at D + 0.5 ms (12 of 64 cases still pass at the top of the tested grid).
   - H200 (2 GPUs): 1.1%–2.6% at D + 0.05 ms (the top value is from a GPU whose slow honest tail loosened D); 2.3%–4.8% at D + 0.5 ms (4 of 16 cases still pass at the top of the tested grid).
   - B200 (2 GPUs): 0.4%–9.3% at D + 0.05 ms (the top value is from a GPU whose slow honest tail loosened D); 1.8%–8.5% at D + 0.5 ms (4 of 16 cases still pass at the top of the tested grid).
   - Measured twice on the same GPU (2 GPUs), the crossing moved by at most 0.15 percentage points.
4. **A second GPU over NVLink is a larger hole than host RAM when the deadline is loose.** Largest share of GPU 0's state that can sit in a second GPU's memory, read over NVLink, while GPU 0's p95 still meets the deadline; strongest tested cheater per case, usually the one that keeps its NVLink path warm ([report](docs/peer-partial-report.md)):
   - GPU pairs measured: H100 7, H200 8, B200 7.
   - Latency regime, D + 0.05 ms: H100 4.7%–5.2%, H200 4.6%–5.7%, B200 0.9%–1.5% with the lender idle; H100 4.1%–4.9%, H200 4.1%–6.2%, B200 1.2%–1.3% with both GPUs challenged at once; at D + 0.5 ms the whole state can sit on the peer.
   - Bandwidth regime, D + 0.05 ms, lender idle: H100 0.0%–0.3% (some fail at the smallest share), H200 18.1%–20.2%, B200 0.0% (some fail at the smallest share) against the standalone honest deadline D; H100 20.5%–21.1%, H200 21.0%–21.2%, B200 0.2%–0.9% against D_int, the p99 of honest runs interleaved with the cheats. The peer adds read bandwidth: the cheat's median falls to 0.90x the honest median.
   - Bandwidth regime, both GPUs challenged at once, D_int + 0.05 ms: H100 7.6%–10.1%, H200 19.7%–20.6%, B200 1.0%–1.0% (the lending GPU must also meet its own deadline).
5. **A separate mask per GPU shrinks the NVLink hole under a tight deadline; a slower mask shrinks it further but slows honest use.** Same measure, both GPUs challenged at once, GPU 0 reading from GPU 1's existing copy so the pair saves memory; one GPU pair per model and regime, mask rounds R = 1 unless stated; values below 1%, the smallest tested share, are interpolated; the same-mask baseline is its own run and differs from item 4 ([report](docs/peer-remask-report.md)):
   - Bandwidth regime, D_int + 0.05 ms: same mask H100 9.1%, H200 13.5% (below item 4's 19.7%–20.6% for H200: a different single pair, a coarser share grid that passes at 10% and misses at 20%, and GPU 0 reading GPU 1's existing copy rather than a separate slice); own mask per GPU, converted on every read, H100 0.7%, H200 0.9%; one shared unmasked copy, each GPU rebuilding its own mask, fails outright: the lending GPU, rebuilding its own mask on every read, misses its own deadline before any memory is shared.
   - Latency regime, D_int + 0.05 ms: same mask H100 4.4%, H200 4.9%; own mask per GPU, converted on every read, H100 1.6%, H200 1.8%; one shared unmasked copy, each GPU rebuilding its own mask, H100 2.0%, H200 1.6%.
   - Own mask per GPU at D_int + 0.5 ms: bandwidth H100 8.4%, H200 10.9%; latency H100 whole state, H200 whole state.
   - Slower mask, R = 4, own mask per GPU, bandwidth regime: H100 0.2% at D_int + 0.05 ms, H100 1.8% at D_int + 0.5 ms; reading and unmasking the state then runs at 60% of memory bandwidth.
   - Slower mask, R = 16, own mask per GPU, bandwidth regime: H100 0.0% at D_int + 0.05 ms, H100 0.5% at D_int + 0.5 ms; reading and unmasking the state then runs at 17% of memory bandwidth.
6. **Above the hideable slice, spot checks give proof.** Chain spot checks (1 opening/challenge [assumed]), H100 kv bandwidth, L = 256: hiding 1.1% means guessing 86% of chains; caught with proof in ~1.2 min [est.]. Verifier: 0.33 GB/GPU-day, 1e+07 hashes [est.].
7. **Timing precision is the deciding parameter.** The slack between D + 0.05 ms and D + 0.5 ms moves the hideable share by several times (items 3 to 5), so the deadline and the verifier's position matter more than any economic input (see the design rule below).
<!-- /KEY:FINDINGS -->

Measured attacks bound the best attack's cost from above: a better cheater may be faster, and every verdict holds
only for the attacks we tested, under the stated assumptions.

## What this means for VCF

- **The challenge works against wholesale cheating.** Offloading or compressing the whole state cannot meet a deadline
  set just above the honest prover's tail.
- **Masking closes the compression route.** Masked state does not compress, and the honest prover can afford the mask.
- **On a single GPU, what remains is a small partial offload to host RAM.** Its size is set by the machine's host-to-GPU read path and
  by how much slack the deadline allows, so each machine needs its own measured tolerance; until it has one, use the
  upper end of the range measured for its GPU model, and the verifier must time answers precisely (same datacentre or closer).
- **A nearby GPU can lend more than host RAM.** Over NVLink a second GPU adds read bandwidth. Under a loose deadline
  a cheater can keep a large slice there in the bandwidth regime, and all of it in the latency regime;
  under a tight deadline, H100 and H200 still leak more to a warm peer than to host RAM (item 4). Challenging every
  GPU at the same moment helps only where the lending GPU's own answer slows down. On NVLink-connected servers
  without per-GPU masks, assume the NVLink share, not the host-RAM share.
- **How to shrink the NVLink hole to about the host-RAM level: three measures together.** (1) Challenge every GPU
  in the server at the same moment and count every GPU, so a lending GPU must answer its own challenge too.
  (2) Give each GPU its own mask, from independent keys: a neighbour's copy is then useless unless every borrowed
  read is converted, which costs time; in large challenges under a tight deadline, sharing one unmasked copy fails
  because the lender must rebuild its own mask on every read, while in short challenges it leaks about as much as
  separate masks (item 5). This only matters when the challenged state fills each GPU's memory; a lender with spare
  memory can simply hold the slice (item 4). A slower mask (more rounds) shrinks the leak further, but an honest GPU
  that has to unmask its state to use it then reads more slowly, so it suits proving that memory is occupied better
  than proving weights in use. (3) Keep the deadline tight and the verifier close: with the R = 1 mask, a loose
  deadline still lets a large share through. What is left is a small slice the timing test cannot see, about the
  size of the host-RAM leak (the two together were not measured); certify it as the machine's tolerance. Spot checks
  catch only hiding above it (item 6).
- **Longer challenges and spot checks are the levers.** Above the hideable share, opening committed chains gives
  proof rather than statistics; see the design rule below.

## Where to look

| Question | Document |
|---|---|
| How much state can hide in host RAM, across machines? | [Masked partial offload](docs/masked-partial-report.md) ("Read this first") |
| Can a second GPU lend memory over NVLink? | [Peer-GPU partial offload](docs/peer-partial-report.md) |
| Does a separate mask per GPU stop that? | [Per-GPU mask study](docs/peer-remask-report.md) |
| Full H100 tables | [H100 results](docs/H100.md) |
| Stronger, adversarial attacks | [Red team](docs/REDTEAM.md), [full-size results](docs/REDTEAM_RESULTS.md) |
| Can a cryptographic mask (ChaCha) keep up with memory? | [Crypto mask](docs/crypto-mask-report.md) |
| Does a smarter codec help the cheater? | [Codec lines](docs/codec-lines-report.md) |
| Is the comparison fair? Cross-GPU drift? | [Fairness review](docs/FAIRNESS.md), [drift review](docs/DRIFT_REVIEW.md) |
| What we set out to build | [PRD](docs/PRD.md), [PRD addendum v2 (masked state)](docs/PRD-addendum-v2.md), [build plan](docs/PLAN.md) |

## Quick start

```bash
python -m pytest -q tests/                                   # CPU reference vs compiled kernels (< 1 min)
python -m neumann.bench --profile cpu --quick --out /tmp/nm  # whole pipeline on a laptop; timings meaningless
modal run modal_app.py::smoke                                # GPU kernel tests on a T4
```

Full runs, regeneration and the results format are under [Run it](#run-it).

## Detailed results

**Results status:** complete T4 and H100 sweeps pass coverage, correctness, source-state identity and raw-sample
audits. `results/latest.json` (read by the front end) is the H100 sweep, `results/20261205T022817369070Z_H100-80GB-HBM3_h100_sharded14.json`; the tables below are from the T4 sweep, `results/20261205T022901106322Z_Tesla-T4_t4_sharded14.json`, and [H100 results](docs/H100.md) has the same tables for H100.
Historical interrupted runs remain archived, not selected.

**How much state a cheater can keep in host RAM depends on the machine.** The same partial-offload grid on 10
separate GPUs (6 H100, 2 H200, 2 B200; KV and weights on one GPU each) is in
[masked partial offload, "Read this first"](docs/masked-partial-report.md). H100 machines fall into a slower and a
faster group, a repeat on the same GPU reproduces its crossing, and masking does not change it. Single-GPU rows in the
design rule below are one machine's value each.

<!-- RESULTS:HEADLINE -->
**Measured on Tesla T4** (run `20261205T022901106322Z_Tesla-T4_t4_sharded14`; assumes prover hardware = Tesla T4). Response time is compute time; the verifier adds the network round trip.

- **kv, bandwidth regime, C = 40960, L = 1024**: honest p99 21.567 ms; fastest full cheat (hybrid_compress_perread, frees 25% of the state's GPU memory) p5 23.974 ms, 1.1x honest. Shortest measured chain with a window at 0.5 ms network uncertainty: L = 256.
- **kv, latency regime, C = 1280, L = 1024**: honest p99 0.985 ms; fastest full cheat (compress_cooperative/s4, frees 25% of the state's GPU memory) p5 1.439 ms, 1.5x honest. No chain length we measured has a window at 0.5 ms network uncertainty.
- **weights, bandwidth regime, C = 40960, L = 1024**: honest p99 21.678 ms; fastest full cheat (hybrid_compress_perread, frees 25% of the state's GPU memory) p5 24.491 ms, 1.1x honest. Shortest measured chain with a window at 0.5 ms network uncertainty: L = 1024.
- **weights, latency regime, C = 1280, L = 1024**: honest p99 0.975 ms; fastest full cheat (compress_cooperative/s4, frees 25% of the state's GPU memory) p5 1.390 ms, 1.4x honest. No chain length we measured has a window at 0.5 ms network uncertainty.
- Mask window on Tesla T4 (kv, vs strongest_tested_attack): window at R = [1] of tested R = [1, 4, 16, 64]; every tested valid memory-freeing attack must miss its matched deadline
- Mask window on Tesla T4 (weights, vs strongest_tested_attack): window at R = [1] of tested R = [1, 4, 16, 64]; every tested valid memory-freeing attack must miss its matched deadline

These are measured attack costs, not security lower bounds. A better cheater may be faster; the observed separating windows apply only to the attacks tested.
<!-- /RESULTS:HEADLINE -->

**Interpretation:** stronger cooperative decoding narrows latency-regime gaps below the assumed network
uncertainty, even at the longest tested chains. The bandwidth regime has larger observed gaps, but the
shortest positive T4 margin is threshold-sensitive; see the [drift review](docs/DRIFT_REVIEW.md).
A full-cheat window does not exclude smaller partial cheats: use the memory/time curve and cheat-budget
table to inspect the remaining memory tolerance. These are conditional measurements, not production
deadline guarantees.

## What is measured, in five minutes

| | |
|---|---|
| **Challenge f** | C parallel chains × L dependent reads of a 64-byte line chosen by a hash; `y` = XOR of the chains' final hashes. Spec: [neumann/ref.py](neumann/ref.py) (NumPy). One CUDA/C++ source, [neumann/kernels.cu](neumann/kernels.cu), is compiled by NVRTC for the GPU and by the host compiler for the CPU. Reference agreement is checked before timing; GPU tests require a GPU. |
| **State** | Real model state in its native bytes (bf16 stays bf16, also on a T4): the **KV cache** from running wikitext-2 through Qwen2.5, and the **weights** of the same model. Never synthetic, tiled or re-encoded. Sizes are far above the GPU's L2 cache. |
| **Response time** | Host wall clock, from having the nonce to having *y* in host memory: launch, kernel, 8-byte copy. The same clock for every method. |
| **Honest prover** | One kernel, the whole chain in registers, L2-only loads, no per-step launches: one thread per chain or four lanes cooperatively fetching a line. The fastest measured layout sets each baseline; fixed overhead (L = 0) and random-read calibration are reported. |
| **Cheaters** | Offload (naive per-step round trip, zero-copy host reads, bulk swap-in, CPU computes *f*), compression (scalar/cooperative per-read decode, zero-prefix wrapper, bulk decode), CPU+GPU hybrids, partial cheating, KV recompute; masked-state CPU/offload and CPU/GPU bulk or per-read regeneration. Every cheater must return exactly the honest *y*. |
| **Window** | Deadline *D* (compute time) with honest p99 ≤ *D* < fastest tested full cheat p5. Below 100 honest samples, use p95 and label it. The verifier adds the round trip; any error in it is time a cheater can use, so we report the gap against assumed 0, 0.05 and 0.5 ms of network uncertainty. |

<!-- RESULTS:PLOTS -->
Source: [`results/20261205T022901106322Z_Tesla-T4_t4_sharded14.json`](results/20261205T022901106322Z_Tesla-T4_t4_sharded14.json).

![Response time versus challenge length](results/20261205T022901106322Z_Tesla-T4_t4_sharded14_time_vs_length.png)

![Memory freed versus extra response time](results/20261205T022901106322Z_Tesla-T4_t4_sharded14_freed_vs_time.png)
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
   line fetch to improve coalescing. Actual PCIe transaction counts were not profiled. Launch configuration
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
_Run `20261205T022901106322Z_Tesla-T4_t4_sharded14` on **Tesla T4** (CUDA driver/runtime API versions 13050/12090, commit `dc7972068157`, 64-byte lines). assumes prover hardware = Tesla T4._

- **kv** state: Qwen/Qwen2.5-1.5B, 0.98 GiB, dtype bfloat16, 36864 tokens of wikitext-2-raw-v1 train
- **weights** state: Qwen/Qwen2.5-1.5B, 2.88 GiB, dtype bfloat16

**Compression ratios on Tesla T4 run** (raw = original bytes / compressed bytes; masked = after the mask)

| state | mask R | codec | ratio | GPU memory freed | random access on GPU |
|---|---|---|---|---|---|
| kv | 0 | bf16_exp4_random_access | 1.326 | 24.6% | yes |
| kv | 0 | bf16_exponent_entropy_bound | 1.491 | 32.9% | no |
| kv | 0 | zlib-6 (sample) | 1.269 | 21.2% | no |
| kv | 0 | lzma-6 (sample) | 1.489 | 32.9% | no |
| kv | 0 | zstd-3 (sample) | 1.293 | 22.7% | no |
| kv | 0 | zstd-19 (sample) | 1.381 | 27.6% | no |
| kv | 0 | lz4 (sample) | 1.012 | 1.2% | no |
| kv | 0 | bf16_bytesplit_zstd-3 (sample) | 1.428 | 30.0% | no |
| kv | 16 | bf16_exp4_random_access (sample) | 0.114 | -775.0% | yes |
| kv | 16 | bf16_exponent_entropy_bound (sample) | 1.000 | 0.0% | no |
| kv | 16 | zlib-6 (sample) | 1.000 | -0.0% | no |
| kv | 16 | lzma-6 (sample) | 1.000 | -0.0% | no |
| kv | 16 | zstd-3 (sample) | 1.000 | -0.0% | no |
| kv | 16 | zstd-19 (sample) | 1.000 | -0.0% | no |
| kv | 16 | lz4 (sample) | 1.000 | -0.0% | no |
| kv | 16 | bf16_bytesplit_zstd-3 (sample) | 1.000 | -0.0% | no |
| kv | 0 | zstd-1_4KB_blocks | 1.250 | 20.0% | no |
| kv | 64 | bf16_exp4_random_access (sample) | 0.114 | -775.0% | yes |
| kv | 64 | bf16_exponent_entropy_bound (sample) | 1.000 | 0.0% | no |
| kv | 64 | zlib-6 (sample) | 1.000 | -0.0% | no |
| kv | 64 | lzma-6 (sample) | 1.000 | -0.0% | no |
| kv | 64 | zstd-3 (sample) | 1.000 | -0.0% | no |
| kv | 64 | zstd-19 (sample) | 1.000 | -0.0% | no |
| kv | 64 | lz4 (sample) | 1.000 | -0.0% | no |
| kv | 64 | bf16_bytesplit_zstd-3 (sample) | 1.000 | -0.0% | no |
| weights | 0 | bf16_exp4_random_access | 1.328 | 24.7% | yes |
| weights | 0 | bf16_exponent_entropy_bound | 1.509 | 33.7% | no |
| weights | 0 | zlib-6 (sample) | 1.258 | 20.5% | no |
| weights | 0 | lzma-6 (sample) | 1.421 | 29.6% | no |
| weights | 0 | zstd-3 (sample) | 1.279 | 21.8% | no |
| weights | 0 | zstd-19 (sample) | 1.309 | 23.6% | no |
| weights | 0 | lz4 (sample) | 1.002 | 0.2% | no |
| weights | 0 | bf16_bytesplit_zstd-3 (sample) | 1.420 | 29.6% | no |
| kv | 1 | bf16_exp4_random_access (sample) | 0.114 | -775.0% | yes |
| kv | 1 | bf16_exponent_entropy_bound (sample) | 1.000 | 0.0% | no |
| kv | 1 | zlib-6 (sample) | 1.000 | -0.0% | no |
| kv | 1 | lzma-6 (sample) | 1.000 | -0.0% | no |
| kv | 1 | zstd-3 (sample) | 1.000 | -0.0% | no |
| kv | 1 | zstd-19 (sample) | 1.000 | -0.0% | no |
| kv | 1 | lz4 (sample) | 1.000 | -0.0% | no |
| kv | 1 | bf16_bytesplit_zstd-3 (sample) | 1.000 | -0.0% | no |
| kv | 4 | bf16_exp4_random_access (sample) | 0.114 | -775.0% | yes |
| kv | 4 | bf16_exponent_entropy_bound (sample) | 1.000 | 0.0% | no |
| kv | 4 | zlib-6 (sample) | 1.000 | -0.0% | no |
| kv | 4 | lzma-6 (sample) | 1.000 | -0.0% | no |
| kv | 4 | zstd-3 (sample) | 1.000 | -0.0% | no |
| kv | 4 | zstd-19 (sample) | 1.000 | -0.0% | no |
| kv | 4 | lz4 (sample) | 1.000 | -0.0% | no |
| kv | 4 | bf16_bytesplit_zstd-3 (sample) | 1.000 | -0.0% | no |
| weights | 1 | bf16_exp4_random_access (sample) | 0.114 | -775.0% | yes |
| weights | 1 | bf16_exponent_entropy_bound (sample) | 1.000 | 0.0% | no |
| weights | 1 | zlib-6 (sample) | 1.000 | -0.0% | no |
| weights | 1 | lzma-6 (sample) | 1.000 | -0.0% | no |
| weights | 1 | zstd-3 (sample) | 1.000 | -0.0% | no |
| weights | 1 | zstd-19 (sample) | 1.000 | -0.0% | no |
| weights | 1 | lz4 (sample) | 1.000 | -0.0% | no |
| weights | 1 | bf16_bytesplit_zstd-3 (sample) | 1.000 | -0.0% | no |
| weights | 0 | zstd-1_4KB_blocks | 1.253 | 20.2% | no |
| weights | 4 | bf16_exp4_random_access (sample) | 0.114 | -775.0% | yes |
| weights | 4 | bf16_exponent_entropy_bound (sample) | 1.000 | 0.0% | no |
| weights | 4 | zlib-6 (sample) | 1.000 | -0.0% | no |
| weights | 4 | lzma-6 (sample) | 1.000 | -0.0% | no |
| weights | 4 | zstd-3 (sample) | 1.000 | -0.0% | no |
| weights | 4 | zstd-19 (sample) | 1.000 | -0.0% | no |
| weights | 4 | lz4 (sample) | 1.000 | -0.0% | no |
| weights | 4 | bf16_bytesplit_zstd-3 (sample) | 1.000 | -0.0% | no |
| weights | 16 | bf16_exp4_random_access (sample) | 0.114 | -775.0% | yes |
| weights | 16 | bf16_exponent_entropy_bound (sample) | 1.000 | 0.0% | no |
| weights | 16 | zlib-6 (sample) | 1.000 | -0.0% | no |
| weights | 16 | lzma-6 (sample) | 1.000 | -0.0% | no |
| weights | 16 | zstd-3 (sample) | 1.000 | -0.0% | no |
| weights | 16 | zstd-19 (sample) | 1.000 | -0.0% | no |
| weights | 16 | lz4 (sample) | 1.000 | -0.0% | no |
| weights | 16 | bf16_bytesplit_zstd-3 (sample) | 1.000 | -0.0% | no |
| weights | 64 | bf16_exp4_random_access (sample) | 0.114 | -775.0% | yes |
| weights | 64 | bf16_exponent_entropy_bound (sample) | 1.000 | 0.0% | no |
| weights | 64 | zlib-6 (sample) | 1.000 | -0.0% | no |
| weights | 64 | lzma-6 (sample) | 1.000 | -0.0% | no |
| weights | 64 | zstd-3 (sample) | 1.000 | -0.0% | no |
| weights | 64 | zstd-19 (sample) | 1.000 | -0.0% | no |
| weights | 64 | lz4 (sample) | 1.000 | -0.0% | no |
| weights | 64 | bf16_bytesplit_zstd-3 (sample) | 1.000 | -0.0% | no |

**Deadline window on Tesla T4** (honest edge = p99 when n ≥ 100, otherwise p95; cheater edge = p5; gap = cheater edge − honest edge)

| state | chains | regime | L | honest median | honest edge (stat, n) | fastest full cheat | its p5 | gap | window at 0.5 ms RTT uncertainty |
|---|---|---|---|---|---|---|---|---|---|
| kv | 1280 | latency | 1024 | 0.968 | 0.985 (p99, 200) | compress_cooperative/s4 (25% freed) | 1.439 | 0.454 | no |
| kv | 1280 | latency | 16 | 0.053 | 0.072 (p99, 200) | compress_cooperative/s4 (25% freed) | 0.066 | -0.006 | no (overhead-dominated) |
| kv | 1280 | latency | 256 | 0.260 | 0.273 (p99, 200) | compress_cooperative/s4 (25% freed) | 0.382 | 0.108 | no |
| kv | 1280 | latency | 64 | 0.091 | 0.106 (p99, 200) | compress_cooperative/s4 (25% freed) | 0.125 | 0.019 | no (overhead-dominated) |
| kv | 40960 | bandwidth | 1024 | 21.540 | 21.567 (p99, 200) | hybrid_compress_perread (25% freed) | 23.974 | 2.408 | yes |
| kv | 40960 | bandwidth | 16 | 0.371 | 0.387 (p99, 200) | hybrid_compress_cooperative/s4 (25% freed) | 0.400 | 0.013 | no |
| kv | 40960 | bandwidth | 256 | 5.415 | 5.431 (p99, 200) | hybrid_compress_perread (25% freed) | 6.020 | 0.589 | yes |
| kv | 40960 | bandwidth | 64 | 1.381 | 1.400 (p99, 200) | hybrid_compress_cooperative/s4 (25% freed) | 1.548 | 0.148 | no |
| weights | 1280 | latency | 1024 | 0.957 | 0.975 (p99, 200) | compress_cooperative/s4 (25% freed) | 1.390 | 0.416 | no |
| weights | 1280 | latency | 16 | 0.052 | 0.057 (p99, 200) | compress_cooperative/s4 (25% freed) | 0.058 | 0.001 | no (overhead-dominated) |
| weights | 1280 | latency | 256 | 0.260 | 0.271 (p99, 200) | compress_cooperative/s4 (25% freed) | 0.366 | 0.095 | no |
| weights | 1280 | latency | 64 | 0.092 | 0.099 (p99, 200) | compress_cooperative/s4 (25% freed) | 0.124 | 0.025 | no (overhead-dominated) |
| weights | 40960 | bandwidth | 1024 | 21.616 | 21.678 (p99, 200) | hybrid_compress_perread (25% freed) | 24.491 | 2.813 | yes |
| weights | 40960 | bandwidth | 16 | 0.371 | 0.390 (p99, 200) | hybrid_compress_cooperative/s4 (25% freed) | 0.408 | 0.017 | no |
| weights | 40960 | bandwidth | 256 | 5.432 | 5.479 (p99, 200) | hybrid_compress_cooperative/s4 (25% freed) | 5.749 | 0.270 | no |
| weights | 40960 | bandwidth | 64 | 1.385 | 1.394 (p99, 200) | hybrid_compress_cooperative/s4 (25% freed) | 1.478 | 0.083 | no |

Honest speed on the cheaters' own GPU runs vs the designated stride-1 honest record (not necessarily the edge-selected layout): median +0.3%, worst 63.5% over 449 cheat points (sharded run: different physical GPUs of the same model).

Fixed per-challenge overhead (honest, L = 0): kv C=1280: 32.5 µs, kv C=40960: 31.8 µs, weights C=1280: 33.6 µs, weights C=40960: 32.1 µs

**Every cheat at L = 256 on Tesla T4** (extra = cheater median − fastest honest median; paired = median of per-nonce differences vs an honest run on the same nonce, which on a T4 depends on what ran before it)

| state | chains | method | stride | memory freed | median ms | p5 ms | extra ms | paired extra ms | slowdown | y matches |
|---|---|---|---|---|---|---|---|---|---|---|
| kv | 1280 | honest/s4 | 4 | 0.0% | 0.260 | 0.256 | – | – | –x | True |
| kv | 1280 | honest/s1 | 1 | 0.0% | 0.271 | 0.267 | – | – | –x | True |
| kv | 1280 | honest/s1 | 1 | 0.0% | 0.272 | 0.268 | – | – | –x | True |
| kv | 1280 | honest/s4 | 4 | 0.0% | 0.262 | 0.258 | – | – | –x | True |
| kv | 1280 | honest/s32 | 32 | 0.0% | 0.348 | 0.343 | – | – | –x | True |
| kv | 1280 | partial_compress@0.99/s1 | 1 | 0.2% | 0.516 | 0.505 | 0.256 | 0.244 | 1.99x | True |
| kv | 1280 | partial_compress@0.99/s32 | 32 | 0.2% | 0.395 | 0.390 | 0.135 | 0.122 | 1.52x | True |
| kv | 1280 | partial_offload@0.99/s1 | 1 | 1.0% | 0.299 | 0.292 | 0.040 | 0.026 | 1.15x | True |
| kv | 1280 | partial_offload@0.99/s4 | 4 | 1.0% | 0.272 | 0.269 | 0.012 | -0.002 | 1.05x | True |
| kv | 1280 | partial_offload@0.99/s32 | 32 | 1.0% | 0.388 | 0.384 | 0.128 | 0.116 | 1.49x | True |
| kv | 1280 | partial_compress@0.95/s1 | 1 | 1.2% | 0.920 | 0.907 | 0.660 | 0.645 | 3.54x | True |
| kv | 1280 | partial_compress@0.95/s32 | 32 | 1.2% | 0.462 | 0.449 | 0.202 | 0.188 | 1.78x | True |
| kv | 1280 | partial_compress@0.9/s1 | 1 | 2.5% | 1.047 | 1.035 | 0.787 | 0.773 | 4.03x | True |
| kv | 1280 | partial_compress@0.9/s32 | 32 | 2.5% | 0.553 | 0.540 | 0.293 | 0.276 | 2.13x | True |
| kv | 1280 | partial_offload@0.95/s1 | 1 | 5.0% | 0.382 | 0.374 | 0.122 | 0.108 | 1.47x | True |
| kv | 1280 | partial_offload@0.95/s4 | 4 | 5.0% | 0.322 | 0.318 | 0.062 | 0.051 | 1.24x | True |
| kv | 1280 | partial_offload@0.95/s32 | 32 | 5.0% | 0.446 | 0.441 | 0.186 | 0.174 | 1.72x | True |
| kv | 1280 | partial_compress@0.75/s1 | 1 | 6.2% | 1.108 | 1.100 | 0.848 | 0.835 | 4.26x | True |
| kv | 1280 | partial_compress@0.75/s32 | 32 | 6.2% | 0.838 | 0.828 | 0.578 | 0.564 | 3.23x | True |
| kv | 1280 | partial_offload@0.9/s1 | 1 | 10.0% | 0.657 | 0.648 | 0.397 | 0.387 | 2.53x | True |
| kv | 1280 | partial_offload@0.9/s4 | 4 | 10.0% | 0.459 | 0.453 | 0.199 | 0.186 | 1.77x | True |
| kv | 1280 | partial_offload@0.9/s32 | 32 | 10.0% | 0.678 | 0.668 | 0.419 | 0.406 | 2.61x | True |
| kv | 1280 | partial_compress@0.5/s1 | 1 | 12.3% | 1.087 | 1.065 | 0.827 | 0.811 | 4.18x | True |
| kv | 1280 | partial_compress@0.5/s32 | 32 | 12.3% | 1.282 | 1.272 | 1.022 | 1.011 | 4.93x | True |
| kv | 1280 | compress_perread/s1 | 1 | 24.6% | 1.077 | 1.062 | 0.817 | 0.806 | 4.15x | True |
| kv | 1280 | compress_cooperative/s4 | 4 | 24.6% | 0.393 | 0.382 | 0.133 | 0.119 | 1.51x | True |
| kv | 1280 | compress_split/s1 | 1 | 24.6% | 1.079 | 1.056 | 0.819 | 0.805 | 4.15x | True |
| kv | 1280 | compress_bulk/s1 | 1 | 24.6% | 13.256 | 13.209 | 12.996 | 12.974 | 51.01x | True |
| kv | 1280 | hybrid_compress_perread@cpu1.0/s1 | 1 | 24.6% | 1.167 | 1.001 | 0.907 | 0.894 | 4.49x | True |
| kv | 1280 | hybrid_compress_cooperative@cpu0.02/s4 | 4 | 24.6% | 0.402 | 0.392 | 0.142 | 0.130 | 1.55x | True |
| kv | 1280 | partial_compress/s1 | 1 | 24.6% | 1.072 | 1.055 | 0.812 | 0.800 | 4.12x | True |
| kv | 1280 | partial_compress/s32 | 32 | 24.6% | 1.829 | 1.820 | 1.569 | 1.556 | 7.04x | True |
| kv | 1280 | partial_offload@0.75/s1 | 1 | 25.0% | 1.154 | 1.149 | 0.895 | 0.883 | 4.44x | True |
| kv | 1280 | partial_offload@0.75/s4 | 4 | 25.0% | 1.060 | 1.051 | 0.800 | 0.787 | 4.08x | True |
| kv | 1280 | partial_offload@0.75/s32 | 32 | 25.0% | 1.133 | 1.127 | 0.873 | 0.859 | 4.36x | True |
| kv | 1280 | partial_comp_offload@host0.05/s1 | 1 | 28.4% | 1.156 | 1.142 | 0.897 | 0.886 | 4.45x | True |
| kv | 1280 | partial_comp_offload@host0.05/s32 | 32 | 28.4% | 1.900 | 1.886 | 1.641 | 1.628 | 7.31x | True |
| kv | 1280 | partial_comp_offload@host0.1/s1 | 1 | 32.1% | 1.239 | 1.228 | 0.980 | 0.966 | 4.77x | True |
| kv | 1280 | partial_comp_offload@host0.1/s32 | 32 | 32.1% | 1.898 | 1.884 | 1.638 | 1.623 | 7.30x | True |
| kv | 1280 | partial_comp_offload@host0.2/s1 | 1 | 39.6% | 1.424 | 1.406 | 1.164 | 1.152 | 5.48x | True |
| kv | 1280 | partial_comp_offload@host0.2/s32 | 32 | 39.6% | 1.812 | 1.798 | 1.552 | 1.538 | 6.97x | True |
| kv | 1280 | partial_offload@0.5/s1 | 1 | 50.0% | 2.129 | 2.116 | 1.869 | 1.855 | 8.19x | True |
| kv | 1280 | partial_offload@0.5/s4 | 4 | 50.0% | 2.093 | 2.087 | 1.833 | 1.819 | 8.06x | True |
| kv | 1280 | partial_offload@0.5/s32 | 32 | 50.0% | 2.111 | 2.105 | 1.851 | 1.837 | 8.12x | True |
| kv | 1280 | partial_comp_offload@host0.4/s1 | 1 | 54.6% | 2.016 | 2.008 | 1.756 | 1.744 | 7.76x | True |
| kv | 1280 | partial_comp_offload@host0.4/s32 | 32 | 54.6% | 1.816 | 1.810 | 1.556 | 1.543 | 6.99x | True |
| kv | 1280 | offload_naive/s1 | 1 | 100.0% | 23.742 | 23.658 | 23.482 | 23.469 | 91.37x | True |
| kv | 1280 | offload_zerocopy/s4 | 4 | 100.0% | 5.234 | 5.225 | 4.974 | 4.961 | 20.14x | True |
| kv | 1280 | offload_zerocopy/s1 | 1 | 100.0% | 7.542 | 7.436 | 7.282 | 7.272 | 29.03x | True |
| kv | 1280 | offload_swapin/s1 | 1 | 100.0% | 168.944 | 168.835 | 168.684 | 168.672 | 650.16x | True |
| kv | 1280 | cpu_compute/s1 | 1 | 100.0% | 1.319 | 1.000 | 1.059 | 1.045 | 5.07x | True |
| kv | 1280 | hybrid_offload_zerocopy@cpu1.0/s4 | 4 | 100.0% | 1.170 | 1.047 | 0.911 | 0.900 | 4.50x | True |
| kv | 1280 | partial_offload/s1 | 1 | 100.0% | 7.528 | 7.425 | 7.268 | 7.256 | 28.97x | True |
| kv | 1280 | partial_offload/s4 | 4 | 100.0% | 5.259 | 5.249 | 4.999 | 4.988 | 20.24x | True |
| kv | 1280 | partial_offload/s32 | 32 | 100.0% | 5.286 | 5.275 | 5.027 | 5.012 | 20.34x | True |
| kv | 40960 | honest/s4 | 4 | 0.0% | 5.415 | 5.404 | – | – | –x | True |
| kv | 40960 | honest/s1 | 1 | 0.0% | 7.129 | 7.099 | – | – | –x | True |
| kv | 40960 | honest/s1 | 1 | 0.0% | 7.107 | 7.065 | – | – | –x | True |
| kv | 40960 | honest/s4 | 4 | 0.0% | 5.419 | 5.408 | – | – | –x | True |
| kv | 40960 | partial_compress@0.99/s1 | 1 | 0.2% | 6.551 | 6.439 | 1.136 | -0.591 | 1.21x | True |
| kv | 40960 | partial_offload@0.99/s1 | 1 | 1.0% | 6.493 | 6.367 | 1.078 | -0.635 | 1.20x | True |
| kv | 40960 | partial_offload@0.99/s4 | 4 | 1.0% | 5.374 | 5.364 | -0.041 | -1.808 | 0.99x | True |
| kv | 40960 | partial_compress@0.95/s1 | 1 | 1.2% | 6.442 | 6.271 | 1.028 | -0.728 | 1.19x | True |
| kv | 40960 | partial_compress@0.9/s1 | 1 | 2.5% | 6.430 | 6.295 | 1.015 | -0.741 | 1.19x | True |
| kv | 40960 | partial_offload@0.95/s1 | 1 | 5.0% | 9.570 | 9.516 | 4.155 | 2.440 | 1.77x | True |
| kv | 40960 | partial_offload@0.95/s4 | 4 | 5.0% | 6.539 | 6.506 | 1.124 | -0.612 | 1.21x | True |
| kv | 40960 | partial_compress@0.75/s1 | 1 | 6.2% | 6.186 | 6.113 | 0.771 | -1.008 | 1.14x | True |
| kv | 40960 | partial_offload@0.9/s1 | 1 | 10.0% | 27.048 | 26.686 | 21.633 | 20.006 | 5.00x | True |
| kv | 40960 | partial_offload@0.9/s4 | 4 | 10.0% | 12.996 | 12.965 | 7.581 | 5.904 | 2.40x | True |
| kv | 40960 | partial_compress@0.5/s1 | 1 | 12.3% | 6.237 | 6.213 | 0.822 | -0.958 | 1.15x | True |
| kv | 40960 | compress_perread/s1 | 1 | 24.6% | 7.237 | 7.204 | 1.822 | 0.022 | 1.34x | True |
| kv | 40960 | compress_cooperative/s4 | 4 | 24.6% | 6.258 | 6.247 | 0.843 | -1.079 | 1.16x | True |
| kv | 40960 | compress_split/s1 | 1 | 24.6% | 7.231 | 7.198 | 1.816 | -0.016 | 1.34x | True |
| kv | 40960 | compress_bulk/s1 | 1 | 24.6% | 20.101 | 20.012 | 14.686 | 12.890 | 3.71x | True |
| kv | 40960 | hybrid_compress_perread@cpu0.2/s1 | 1 | 24.6% | 6.070 | 6.020 | 0.655 | -1.225 | 1.12x | True |
| kv | 40960 | hybrid_compress_cooperative@cpu0.05/s4 | 4 | 24.6% | 6.047 | 6.036 | 0.632 | -1.375 | 1.12x | True |
| kv | 40960 | partial_compress/s1 | 1 | 24.6% | 7.211 | 7.180 | 1.796 | 0.016 | 1.33x | True |
| kv | 40960 | partial_offload@0.75/s1 | 1 | 25.0% | 84.686 | 82.986 | 79.271 | 77.601 | 15.64x | True |
| kv | 40960 | partial_offload@0.75/s4 | 4 | 25.0% | 32.361 | 32.296 | 26.946 | 25.304 | 5.98x | True |
| kv | 40960 | partial_comp_offload@host0.05/s1 | 1 | 28.4% | 9.028 | 8.987 | 3.613 | 1.840 | 1.67x | True |
| kv | 40960 | partial_comp_offload@host0.1/s1 | 1 | 32.1% | 20.741 | 20.555 | 15.326 | 13.649 | 3.83x | True |
| kv | 40960 | partial_comp_offload@host0.2/s1 | 1 | 39.6% | 55.438 | 55.173 | 50.023 | 48.409 | 10.24x | True |
| kv | 40960 | partial_offload@0.5/s1 | 1 | 50.0% | 202.359 | 197.747 | 196.944 | 195.276 | 37.37x | True |
| kv | 40960 | partial_offload@0.5/s4 | 4 | 50.0% | 64.646 | 64.556 | 59.231 | 57.571 | 11.94x | True |
| kv | 40960 | partial_comp_offload@host0.4/s1 | 1 | 54.6% | 149.074 | 143.865 | 143.660 | 141.982 | 27.53x | True |
| kv | 40960 | offload_naive/s1 | 1 | 99.7% | 522.819 | 521.620 | 517.404 | 515.754 | 96.55x | True |
| kv | 40960 | recompute/s1 | 1 | 100.0% | 43384.890 | 43367.450 | 43379.475 | 43377.592 | 8012.05x | True |
| kv | 40960 | offload_zerocopy/s4 | 4 | 100.0% | 165.595 | 161.077 | 160.180 | 158.541 | 30.58x | True |
| kv | 40960 | offload_zerocopy/s1 | 1 | 100.0% | 645.450 | 642.229 | 640.036 | 638.442 | 119.20x | True |
| kv | 40960 | offload_swapin/s1 | 1 | 100.0% | 175.564 | 175.521 | 170.149 | 168.550 | 32.42x | True |
| kv | 40960 | cpu_compute/s1 | 1 | 100.0% | 26.967 | 26.757 | 21.552 | 19.902 | 4.98x | True |
| kv | 40960 | hybrid_offload_zerocopy@cpu1.0/s4 | 4 | 100.0% | 27.200 | 26.874 | 21.785 | 20.097 | 5.02x | True |
| kv | 40960 | partial_offload/s1 | 1 | 100.0% | 647.633 | 642.501 | 642.218 | 640.642 | 119.60x | True |
| kv | 40960 | partial_offload/s4 | 4 | 100.0% | 167.851 | 162.344 | 162.436 | 160.786 | 31.00x | True |
| weights | 1280 | honest/s4 | 4 | 0.0% | 0.260 | 0.256 | – | – | –x | True |
| weights | 1280 | honest/s1 | 1 | 0.0% | 0.270 | 0.268 | – | – | –x | True |
| weights | 1280 | honest/s1 | 1 | 0.0% | 0.272 | 0.267 | – | – | –x | True |
| weights | 1280 | honest/s4 | 4 | 0.0% | 0.259 | 0.256 | – | – | –x | True |
| weights | 1280 | honest/s32 | 32 | 0.0% | 0.347 | 0.341 | – | – | –x | True |
| weights | 1280 | partial_compress@0.99/s1 | 1 | 0.2% | 0.512 | 0.500 | 0.252 | 0.242 | 1.97x | True |
| weights | 1280 | partial_compress@0.99/s32 | 32 | 0.2% | 0.392 | 0.387 | 0.132 | 0.121 | 1.51x | True |
| weights | 1280 | partial_offload@0.99/s1 | 1 | 1.0% | 0.304 | 0.300 | 0.044 | 0.033 | 1.17x | True |
| weights | 1280 | partial_offload@0.99/s4 | 4 | 1.0% | 0.277 | 0.271 | 0.016 | 0.005 | 1.06x | True |
| weights | 1280 | partial_offload@0.99/s32 | 32 | 1.0% | 0.394 | 0.389 | 0.134 | 0.123 | 1.51x | True |
| weights | 1280 | partial_compress@0.95/s1 | 1 | 1.2% | 0.912 | 0.895 | 0.651 | 0.639 | 3.50x | True |
| weights | 1280 | partial_compress@0.95/s32 | 32 | 1.2% | 0.456 | 0.447 | 0.195 | 0.185 | 1.75x | True |
| weights | 1280 | partial_compress@0.9/s1 | 1 | 2.5% | 1.038 | 1.031 | 0.777 | 0.767 | 3.99x | True |
| weights | 1280 | partial_compress@0.9/s32 | 32 | 2.5% | 0.546 | 0.536 | 0.285 | 0.274 | 2.10x | True |
| weights | 1280 | partial_offload@0.95/s1 | 1 | 5.0% | 0.450 | 0.443 | 0.189 | 0.178 | 1.73x | True |
| weights | 1280 | partial_offload@0.95/s4 | 4 | 5.0% | 0.385 | 0.381 | 0.125 | 0.114 | 1.48x | True |
| weights | 1280 | partial_offload@0.95/s32 | 32 | 5.0% | 0.502 | 0.498 | 0.242 | 0.231 | 1.93x | True |
| weights | 1280 | partial_compress@0.75/s1 | 1 | 6.2% | 1.083 | 1.073 | 0.822 | 0.810 | 4.16x | True |
| weights | 1280 | partial_compress@0.75/s32 | 32 | 6.2% | 0.831 | 0.821 | 0.571 | 0.560 | 3.19x | True |
| weights | 1280 | partial_offload@0.9/s1 | 1 | 10.0% | 0.656 | 0.650 | 0.396 | 0.385 | 2.52x | True |
| weights | 1280 | partial_offload@0.9/s4 | 4 | 10.0% | 0.536 | 0.531 | 0.275 | 0.264 | 2.06x | True |
| weights | 1280 | partial_offload@0.9/s32 | 32 | 10.0% | 0.687 | 0.681 | 0.426 | 0.417 | 2.64x | True |
| weights | 1280 | partial_compress@0.5/s1 | 1 | 12.4% | 1.043 | 1.032 | 0.782 | 0.772 | 4.00x | True |
| weights | 1280 | partial_compress@0.5/s32 | 32 | 12.4% | 1.279 | 1.266 | 1.019 | 1.009 | 4.91x | True |
| weights | 1280 | compress_perread/s1 | 1 | 24.7% | 1.023 | 1.011 | 0.762 | 0.751 | 3.93x | True |
| weights | 1280 | compress_cooperative/s4 | 4 | 24.7% | 0.373 | 0.366 | 0.113 | 0.100 | 1.43x | True |
| weights | 1280 | compress_split/s1 | 1 | 24.7% | 1.032 | 1.012 | 0.772 | 0.757 | 3.96x | True |
| weights | 1280 | compress_bulk/s1 | 1 | 24.7% | 37.831 | 37.623 | 37.570 | 37.547 | 145.29x | True |
| weights | 1280 | hybrid_compress_perread@cpu1.0/s1 | 1 | 24.7% | 3.273 | 1.051 | 3.013 | 3.001 | 12.57x | True |
| weights | 1280 | hybrid_compress_cooperative@cpu0.02/s4 | 4 | 24.7% | 0.475 | 0.374 | 0.215 | 0.199 | 1.82x | True |
| weights | 1280 | partial_compress/s1 | 1 | 24.7% | 1.019 | 1.008 | 0.759 | 0.750 | 3.91x | True |
| weights | 1280 | partial_compress/s32 | 32 | 24.7% | 1.815 | 1.811 | 1.555 | 1.543 | 6.97x | True |
| weights | 1280 | partial_offload@0.75/s1 | 1 | 25.0% | 1.608 | 1.598 | 1.348 | 1.338 | 6.18x | True |
| weights | 1280 | partial_offload@0.75/s4 | 4 | 25.0% | 1.608 | 1.602 | 1.347 | 1.336 | 6.17x | True |
| weights | 1280 | partial_offload@0.75/s32 | 32 | 25.0% | 1.618 | 1.610 | 1.357 | 1.346 | 6.21x | True |
| weights | 1280 | partial_comp_offload@host0.05/s1 | 1 | 28.5% | 1.157 | 1.145 | 0.897 | 0.884 | 4.44x | True |
| weights | 1280 | partial_comp_offload@host0.05/s32 | 32 | 28.5% | 1.911 | 1.904 | 1.651 | 1.639 | 7.34x | True |
| weights | 1280 | partial_comp_offload@host0.1/s1 | 1 | 32.2% | 1.248 | 1.241 | 0.988 | 0.975 | 4.79x | True |
| weights | 1280 | partial_comp_offload@host0.1/s32 | 32 | 32.2% | 1.902 | 1.893 | 1.642 | 1.631 | 7.31x | True |
| weights | 1280 | partial_comp_offload@host0.2/s1 | 1 | 39.7% | 1.441 | 1.431 | 1.180 | 1.167 | 5.53x | True |
| weights | 1280 | partial_comp_offload@host0.2/s32 | 32 | 39.7% | 1.801 | 1.791 | 1.541 | 1.529 | 6.92x | True |
| weights | 1280 | partial_offload@0.5/s1 | 1 | 50.0% | 3.819 | 3.801 | 3.558 | 3.549 | 14.66x | True |
| weights | 1280 | partial_offload@0.5/s4 | 4 | 50.0% | 3.789 | 3.778 | 3.529 | 3.518 | 14.55x | True |
| weights | 1280 | partial_offload@0.5/s32 | 32 | 50.0% | 3.812 | 3.800 | 3.552 | 3.541 | 14.64x | True |
| weights | 1280 | partial_comp_offload@host0.4/s1 | 1 | 54.9% | 3.059 | 3.048 | 2.798 | 2.789 | 11.75x | True |
| weights | 1280 | partial_comp_offload@host0.4/s32 | 32 | 54.9% | 3.052 | 3.036 | 2.792 | 2.781 | 11.72x | True |
| weights | 1280 | offload_naive/s1 | 1 | 100.0% | 25.189 | 25.099 | 24.929 | 24.917 | 96.74x | True |
| weights | 1280 | offload_zerocopy/s4 | 4 | 100.0% | 7.803 | 7.798 | 7.543 | 7.532 | 29.97x | True |
| weights | 1280 | offload_zerocopy/s1 | 1 | 100.0% | 8.883 | 8.811 | 8.623 | 8.608 | 34.11x | True |
| weights | 1280 | offload_swapin/s1 | 1 | 100.0% | 492.794 | 492.583 | 492.534 | 492.520 | 1892.54x | True |
| weights | 1280 | cpu_compute/s1 | 1 | 100.0% | 1.130 | 0.996 | 0.870 | 0.856 | 4.34x | True |
| weights | 1280 | hybrid_offload_zerocopy@cpu1.0/s4 | 4 | 100.0% | 1.065 | 0.988 | 0.805 | 0.795 | 4.09x | True |
| weights | 1280 | partial_offload/s1 | 1 | 100.0% | 8.856 | 8.810 | 8.595 | 8.586 | 34.01x | True |
| weights | 1280 | partial_offload/s4 | 4 | 100.0% | 7.810 | 7.800 | 7.550 | 7.539 | 29.99x | True |
| weights | 1280 | partial_offload/s32 | 32 | 100.0% | 7.863 | 7.852 | 7.602 | 7.589 | 30.20x | True |
| weights | 40960 | honest/s4 | 4 | 0.0% | 5.432 | 5.422 | – | – | –x | True |
| weights | 40960 | honest/s1 | 1 | 0.0% | 7.135 | 7.106 | – | – | –x | True |
| weights | 40960 | honest/s1 | 1 | 0.0% | 7.126 | 7.097 | – | – | –x | True |
| weights | 40960 | honest/s4 | 4 | 0.0% | 5.432 | 5.422 | – | – | –x | True |
| weights | 40960 | partial_compress@0.99/s1 | 1 | 0.2% | 6.426 | 6.384 | 0.994 | -0.714 | 1.18x | True |
| weights | 40960 | partial_offload@0.99/s1 | 1 | 1.0% | 6.286 | 6.238 | 0.855 | -0.861 | 1.16x | True |
| weights | 40960 | partial_offload@0.99/s4 | 4 | 1.0% | 5.386 | 5.379 | -0.046 | -1.791 | 0.99x | True |
| weights | 40960 | partial_compress@0.95/s1 | 1 | 1.2% | 6.244 | 6.198 | 0.812 | -0.914 | 1.15x | True |
| weights | 40960 | partial_compress@0.9/s1 | 1 | 2.5% | 6.258 | 6.189 | 0.826 | -0.905 | 1.15x | True |
| weights | 40960 | partial_offload@0.95/s1 | 1 | 5.0% | 10.335 | 10.265 | 4.903 | 3.222 | 1.90x | True |
| weights | 40960 | partial_offload@0.95/s4 | 4 | 5.0% | 7.976 | 7.949 | 2.544 | 0.838 | 1.47x | True |
| weights | 40960 | partial_compress@0.75/s1 | 1 | 6.2% | 6.091 | 6.043 | 0.659 | -1.066 | 1.12x | True |
| weights | 40960 | partial_offload@0.9/s1 | 1 | 10.0% | 28.830 | 28.740 | 23.399 | 21.744 | 5.31x | True |
| weights | 40960 | partial_offload@0.9/s4 | 4 | 10.0% | 16.556 | 16.132 | 11.124 | 9.480 | 3.05x | True |
| weights | 40960 | partial_compress@0.5/s1 | 1 | 12.4% | 6.246 | 6.233 | 0.815 | -0.929 | 1.15x | True |
| weights | 40960 | compress_perread/s1 | 1 | 24.7% | 7.536 | 7.502 | 2.104 | 0.236 | 1.39x | True |
| weights | 40960 | compress_cooperative/s4 | 4 | 24.7% | 6.313 | 6.302 | 0.881 | -1.110 | 1.16x | True |
| weights | 40960 | compress_split/s1 | 1 | 24.7% | 7.512 | 7.479 | 2.081 | 0.135 | 1.38x | True |
| weights | 40960 | compress_bulk/s1 | 1 | 24.7% | 44.667 | 44.571 | 39.236 | 37.388 | 8.22x | True |
| weights | 40960 | hybrid_compress_perread@cpu0.2/s1 | 1 | 24.7% | 7.985 | 6.282 | 2.553 | 0.753 | 1.47x | True |
| weights | 40960 | hybrid_compress_cooperative@cpu0.1/s4 | 4 | 24.7% | 5.772 | 5.749 | 0.340 | -1.585 | 1.06x | True |
| weights | 40960 | partial_compress/s1 | 1 | 24.7% | 7.536 | 7.503 | 2.105 | 0.354 | 1.39x | True |
| weights | 40960 | partial_offload@0.75/s1 | 1 | 25.0% | 151.816 | 147.689 | 146.385 | 144.746 | 27.95x | True |
| weights | 40960 | partial_offload@0.75/s4 | 4 | 25.0% | 51.623 | 50.171 | 46.191 | 44.537 | 9.50x | True |
| weights | 40960 | partial_comp_offload@host0.05/s1 | 1 | 28.5% | 10.344 | 10.288 | 4.913 | 3.204 | 1.90x | True |
| weights | 40960 | partial_comp_offload@host0.1/s1 | 1 | 32.2% | 24.986 | 24.824 | 19.554 | 17.906 | 4.60x | True |
| weights | 40960 | partial_comp_offload@host0.2/s1 | 1 | 39.7% | 97.348 | 94.766 | 91.916 | 90.272 | 17.92x | True |
| weights | 40960 | partial_offload@0.5/s1 | 1 | 50.0% | 390.749 | 387.096 | 385.317 | 383.673 | 71.94x | True |
| weights | 40960 | partial_offload@0.5/s4 | 4 | 50.0% | 121.390 | 119.197 | 115.958 | 114.319 | 22.35x | True |
| weights | 40960 | partial_comp_offload@host0.4/s1 | 1 | 54.9% | 287.869 | 282.782 | 282.437 | 280.800 | 53.00x | True |
| weights | 40960 | offload_naive/s1 | 1 | 99.9% | 532.667 | 523.418 | 527.235 | 525.010 | 98.07x | True |
| weights | 40960 | offload_zerocopy/s4 | 4 | 100.0% | 248.168 | 243.445 | 242.736 | 241.073 | 45.69x | True |
| weights | 40960 | offload_zerocopy/s1 | 1 | 100.0% | 868.674 | 863.682 | 863.242 | 861.559 | 159.93x | True |
| weights | 40960 | offload_swapin/s1 | 1 | 100.0% | 499.557 | 499.310 | 494.125 | 492.454 | 91.97x | True |
| weights | 40960 | cpu_compute/s1 | 1 | 100.0% | 27.333 | 27.046 | 21.901 | 20.212 | 5.03x | True |
| weights | 40960 | hybrid_offload_zerocopy@cpu1.0/s4 | 4 | 100.0% | 27.473 | 27.293 | 22.041 | 20.354 | 5.06x | True |
| weights | 40960 | partial_offload/s1 | 1 | 100.0% | 853.023 | 847.611 | 847.591 | 845.950 | 157.05x | True |
| weights | 40960 | partial_offload/s4 | 4 | 100.0% | 247.964 | 243.624 | 242.532 | 240.892 | 45.65x | True |

**Cheat budget on Tesla T4**: most GPU memory any valid cheat frees while its p95 ≤ deadline (deadline = honest edge × (1 + slack) + network uncertainty; edge = p99 when n ≥ 100, otherwise p95)

| state | chains | L | slack | net ms | max memory freed | by |
|---|---|---|---|---|---|---|
| kv | 1280 | 256 | 0.0 | 0.0 | 0.0% | None |
| kv | 1280 | 256 | 0.0 | 0.5 | 24.6% | compress_cooperative/s4 |
| kv | 1280 | 256 | 0.25 | 0.0 | 5.0% | partial_offload@0.95/s4 |
| kv | 1280 | 256 | 0.25 | 0.5 | 24.6% | compress_cooperative/s4 |
| kv | 1280 | 256 | 1.0 | 0.0 | 24.6% | compress_cooperative/s4 |
| kv | 1280 | 256 | 1.0 | 0.5 | 24.6% | compress_cooperative/s4 |
| kv | 40960 | 256 | 0.0 | 0.0 | 1.0% | partial_offload@0.99/s4 |
| kv | 40960 | 256 | 0.0 | 0.5 | 1.0% | partial_offload@0.99/s4 |
| kv | 40960 | 256 | 0.25 | 0.0 | 24.6% | compress_cooperative/s4 |
| kv | 40960 | 256 | 0.25 | 0.5 | 24.6% | compress_perread/s1 |
| kv | 40960 | 256 | 1.0 | 0.0 | 28.4% | partial_comp_offload@host0.05/s1 |
| kv | 40960 | 256 | 1.0 | 0.5 | 28.4% | partial_comp_offload@host0.05/s1 |
| weights | 1280 | 256 | 0.0 | 0.0 | 0.0% | None |
| weights | 1280 | 256 | 0.0 | 0.5 | 24.7% | compress_cooperative/s4 |
| weights | 1280 | 256 | 0.25 | 0.0 | 1.0% | partial_offload@0.99/s1 |
| weights | 1280 | 256 | 0.25 | 0.5 | 24.7% | compress_cooperative/s4 |
| weights | 1280 | 256 | 1.0 | 0.0 | 24.7% | compress_cooperative/s4 |
| weights | 1280 | 256 | 1.0 | 0.5 | 24.7% | compress_cooperative/s4 |
| weights | 40960 | 256 | 0.0 | 0.0 | 1.0% | partial_offload@0.99/s4 |
| weights | 40960 | 256 | 0.0 | 0.5 | 1.0% | partial_offload@0.99/s4 |
| weights | 40960 | 256 | 0.25 | 0.0 | 24.7% | compress_cooperative/s4 |
| weights | 40960 | 256 | 0.25 | 0.5 | 24.7% | compress_cooperative/s4 |
| weights | 40960 | 256 | 1.0 | 0.0 | 28.5% | partial_comp_offload@host0.05/s1 |
| weights | 40960 | 256 | 1.0 | 0.5 | 28.5% | partial_comp_offload@host0.05/s1 |

**Masked state on Tesla T4** (L = 256)

| state | R | mask GB/s | % of theoretical memory BW | honest edge ms | mask_cpu_compute p5 ms | mask_offload_zerocopy p5 ms | mask_regen_bulk p5 ms | mask_regen_cooperative p5 ms | mask_regen_gpu_bulk p5 ms | mask_regen_perread p5 ms |
|---|---|---|---|---|---|---|---|---|---|---|
| kv | 1 | 625.9 | 196% | 5.431 | 26.712 | 160.870 | 2313.837 | 6.218 | 27.481 | 7.166 |
| kv | 4 | 180.0 | 56% | 5.428 | 26.727 | 161.111 | 2314.331 | 6.212 | 27.439 | 7.622 |
| kv | 16 | 49.1 | 15% | 5.440 | 26.795 | 161.041 | 2357.061 | 9.792 | 28.300 | 14.682 |
| kv | 64 | 25.7 | 8% | 5.438 | 26.757 | 160.576 | 2379.610 | 28.994 | 58.659 | 42.354 |
| weights | 1 | 634.8 | 198% | 5.455 | 27.153 | 243.729 | 6839.325 | 6.267 | 69.963 | 7.494 |
| weights | 4 | 180.9 | 57% | 5.451 | 27.059 | 243.971 | 6827.157 | 6.233 | 69.825 | 6.939 |
| weights | 16 | 87.5 | 27% | 5.454 | 27.092 | 243.269 | 6771.076 | 9.806 | 74.619 | 12.766 |
| weights | 64 | 27.9 | 9% | 5.451 | 26.995 | 243.047 | 6878.364 | 28.854 | 163.251 | 37.705 |

- `Mask window on Tesla T4 (kv, vs mask_cpu_compute): window at R = [1] of tested R = [1, 4, 16, 64]`
- `Mask window on Tesla T4 (kv, vs mask_offload_zerocopy): window at R = [1] of tested R = [1, 4, 16, 64]`
- `Mask window on Tesla T4 (kv, vs mask_regen_bulk): window at R = [1] of tested R = [1, 4, 16, 64]`
- `Mask window on Tesla T4 (kv, vs mask_regen_cooperative): window at R = [1] of tested R = [1, 4, 16, 64]`
- `Mask window on Tesla T4 (kv, vs mask_regen_gpu_bulk): window at R = [1] of tested R = [1, 4, 16, 64]`
- `Mask window on Tesla T4 (kv, vs mask_regen_perread): window at R = [1] of tested R = [1, 4, 16, 64]`
- `Mask window on Tesla T4 (kv, vs strongest_tested_attack): window at R = [1] of tested R = [1, 4, 16, 64]; every tested valid memory-freeing attack must miss its matched deadline`
- `Mask window on Tesla T4 (weights, vs mask_cpu_compute): window at R = [1] of tested R = [1, 4, 16, 64]`
- `Mask window on Tesla T4 (weights, vs mask_offload_zerocopy): window at R = [1] of tested R = [1, 4, 16, 64]`
- `Mask window on Tesla T4 (weights, vs mask_regen_bulk): window at R = [1] of tested R = [1, 4, 16, 64]`
- `Mask window on Tesla T4 (weights, vs mask_regen_cooperative): window at R = [1] of tested R = [1, 4, 16, 64]`
- `Mask window on Tesla T4 (weights, vs mask_regen_gpu_bulk): window at R = [1] of tested R = [1, 4, 16, 64]`
- `Mask window on Tesla T4 (weights, vs mask_regen_perread): window at R = [1] of tested R = [1, 4, 16, 64]`
- `Mask window on Tesla T4 (weights, vs strongest_tested_attack): window at R = [1] of tested R = [1, 4, 16, 64]; every tested valid memory-freeing attack must miss its matched deadline`

**Honest kernel vs the random-read ceiling on Tesla T4** (ceiling = same reads with independent addresses)

| state | chains | L | honest reads/s | ceiling reads/s | honest / ceiling |
|---|---|---|---|---|---|
| kv | 40960 | 16 | 1.77e+09 | 7.1e+08 | 2.49 |
| kv | 40960 | 64 | 1.9e+09 | 7.37e+08 | 2.58 |
| kv | 40960 | 256 | 1.94e+09 | 7.45e+08 | 2.60 |
| kv | 40960 | 1024 | 1.95e+09 | 1.24e+09 | 1.57 |
| kv | 1280 | 16 | 3.89e+08 | 3.7e+08 | 1.05 |
| kv | 1280 | 64 | 9.61e+08 | 9.94e+08 | 0.97 |
| kv | 1280 | 256 | 1.26e+09 | 1.46e+09 | 0.86 |
| kv | 1280 | 1024 | 1.35e+09 | 1.66e+09 | 0.81 |
| weights | 40960 | 16 | 1.77e+09 | 7.04e+08 | 2.51 |
| weights | 40960 | 64 | 1.89e+09 | 1.26e+09 | 1.50 |
| weights | 40960 | 256 | 1.93e+09 | 1.29e+09 | 1.50 |
| weights | 40960 | 1024 | 1.94e+09 | 1.14e+09 | 1.70 |
| weights | 1280 | 16 | 3.91e+08 | 3.88e+08 | 1.01 |
| weights | 1280 | 64 | 9.63e+08 | 9.91e+08 | 0.97 |
| weights | 1280 | 256 | 1.26e+09 | 1.47e+09 | 0.85 |
| weights | 1280 | 1024 | 1.37e+09 | 1.68e+09 | 0.81 |

**Skipped** (with reason):

- kv compress_bulk: bf16 codec on the masked state has ratio 0.114 (< 1, on a 64 MiB sample): it frees no memory, nothing to time
- weights compress_bulk: bf16 codec on the masked state has ratio 0.114 (< 1, on a 64 MiB sample): it frees no memory, nothing to time
<!-- /RESULTS:TABLES -->

</details>

## Is cheating worth it? A design rule from measured numbers

**Chain length: everything in this section is at L = 256**, not the L = 1,024 of the headline at the top of this
README (where the fastest full cheat is 1.1x honest). Partial-offload cheats and every masked attack were measured
only at L = 256, so that is the only length where the masked comparison and the hideable shares exist. Each line
of the printout below names its L.

**Timing decides, not economics.** [neumann/game.py](neumann/game.py) finds u\*, the smallest timing
uncertainty at which some tested attack pays. u\* does not move when the economic inputs of the earlier decision
model (gain/penalty, audit budget, false-alarm rate) change 0.1–100x (`u_star_sensitivity` in
`results/game_latest.json`), so we no longer report them. Detection comes from the deadline plus chain spot
checks. The output is a design rule built from measured timings, not a game-theory model. [neumann/rule.py](neumann/rule.py) turns u\*
into the questions a deployer asks. Every number below is tagged **measured** (from a saved results file),
**sourced** (URL in the JSON), **spec** (vendor sheet), **assumed** (editable, in one place at the top of
`rule.py`) or **estimated** (computed from those with a stated model).

```
python -m neumann.game --readme README.md    # inputs found by game.discover(); writes results/game_latest.json
```

<!-- GAME:SUMMARY -->
```
Timing decides, not economics: u* (L = 256) does not change at all when the economic inputs of the old decision model move 0.1x–100x.

DESIGN RULE (L = 256; verifier same datacentre, u = 0.1 ms [assumed]): a cheater can keep this much of the state in host RAM and still meet every deadline:
  H100 kv, unmasked, bandwidth: 0.088% [est.; measured-fit 0% measured; PCIe spec bound 0.19%] = 3.7 MB/GPU; 10,000 GPUs ≈ 9 GPUs of memory [est.]
  H100 kv, unmasked, bandwidth: 1% [est.; measured-fit 1% measured; PCIe spec bound 0.21%] = 42 MB/GPU; 10,000 GPUs ≈ 100 GPUs of memory [est.] ⚠ beats the PCIe bound: honest baseline is the limit here
  H100 kv, unmasked, bandwidth: 2.2% [est.; measured-fit 2% measured; PCIe spec bound 0.2%] = 95 MB/GPU; 10,000 GPUs ≈ 224 GPUs of memory [est.] ⚠ beats the PCIe bound: honest baseline is the limit here
  H100 kv, masked, bandwidth: 0.096% [est.; measured-fit 0% estimated; PCIe spec bound 0.21%] = 4.1 MB/GPU; 10,000 GPUs ≈ 10 GPUs of memory [est.]
  H100 kv, masked, bandwidth: 1% [est.; measured-fit 1% measured; PCIe spec bound 0.2%] = 42 MB/GPU; 10,000 GPUs ≈ 100 GPUs of memory [est.] ⚠ beats the PCIe bound: honest baseline is the limit here
  H100 kv, masked, bandwidth: 1% [est.; measured-fit 1% measured; PCIe spec bound 0.21%] = 42 MB/GPU; 10,000 GPUs ≈ 100 GPUs of memory [est.] ⚠ beats the PCIe bound: honest baseline is the limit here
  H100 kv, masked, bandwidth: 2.3% [est.; measured-fit 2% measured; PCIe spec bound 0.26%] = 98 MB/GPU; 10,000 GPUs ≈ 231 GPUs of memory [est.] ⚠ beats the PCIe bound: honest baseline is the limit here
  H100 weights, unmasked, bandwidth: 0.084% [est.; measured-fit 0% measured; PCIe spec bound 0.16%] = 13 MB/GPU; 10,000 GPUs ≈ 8 GPUs of memory [est.]
  H100 weights, unmasked, bandwidth: 1% [est.; measured-fit 1% measured; PCIe spec bound 0.25%] = 0.15 GB/GPU; 10,000 GPUs ≈ 100 GPUs of memory [est.] ⚠ beats the PCIe bound: honest baseline is the limit here
  H100 weights, unmasked, bandwidth: 1.1% [est.; measured-fit 1% measured; PCIe spec bound 0.26%] = 0.16 GB/GPU; 10,000 GPUs ≈ 105 GPUs of memory [est.] ⚠ beats the PCIe bound: honest baseline is the limit here
  H100 weights, masked, bandwidth: 0.087% [est.; measured-fit 0% estimated; PCIe spec bound 0.16%] = 13 MB/GPU; 10,000 GPUs ≈ 9 GPUs of memory [est.]
  H100 weights, masked, bandwidth: 1% [est.; measured-fit 1% measured; PCIe spec bound 0.28%] = 0.15 GB/GPU; 10,000 GPUs ≈ 100 GPUs of memory [est.] ⚠ beats the PCIe bound: honest baseline is the limit here
  H100 weights, masked, bandwidth: 1% [est.; measured-fit 1% measured; PCIe spec bound 0.25%] = 0.15 GB/GPU; 10,000 GPUs ≈ 100 GPUs of memory [est.] ⚠ beats the PCIe bound: honest baseline is the limit here
  H100 weights, masked, bandwidth: 1% [est.; measured-fit 1% measured; PCIe spec bound 0.2%] = 0.16 GB/GPU; 10,000 GPUs ≈ 104 GPUs of memory [est.] ⚠ beats the PCIe bound: honest baseline is the limit here
  H100 kv, unmasked, latency: 1.8% [est.; measured-fit 1% measured; PCIe spec bound 5.4%] = 75 MB/GPU; 10,000 GPUs ≈ 178 GPUs of memory [est.]
  H100 kv, unmasked, latency: 1% [est.; measured-fit 1% measured; PCIe spec bound 4.7%] = 42 MB/GPU; 10,000 GPUs ≈ 100 GPUs of memory [est.]
  H100 kv, unmasked, latency: 6.3% [est.; measured-fit 5% measured; PCIe spec bound 4.8%] = 0.27 GB/GPU; 10,000 GPUs ≈ 629 GPUs of memory [est.] ⚠ beats the PCIe bound: honest baseline is the limit here
  H100 kv, masked, latency: 1.9% [est.; measured-fit 1% estimated; PCIe spec bound 6.2%] = 82 MB/GPU; 10,000 GPUs ≈ 195 GPUs of memory [est.]
  H100 kv, masked, latency: 1% [est.; measured-fit 1% measured; PCIe spec bound 4.8%] = 42 MB/GPU; 10,000 GPUs ≈ 100 GPUs of memory [est.]
  H100 kv, masked, latency: 1% [est.; measured-fit 1% measured; PCIe spec bound 5%] = 42 MB/GPU; 10,000 GPUs ≈ 100 GPUs of memory [est.]
  H100 kv, masked, latency: 5.9% [est.; measured-fit 5% measured; PCIe spec bound 4.8%] = 0.25 GB/GPU; 10,000 GPUs ≈ 585 GPUs of memory [est.] ⚠ beats the PCIe bound: honest baseline is the limit here
  H100 weights, unmasked, latency: 1.4% [est.; measured-fit 1% measured; PCIe spec bound 4.8%] = 0.21 GB/GPU; 10,000 GPUs ≈ 140 GPUs of memory [est.]
  H100 weights, unmasked, latency: 1% [est.; measured-fit 1% measured; PCIe spec bound 4.7%] = 0.15 GB/GPU; 10,000 GPUs ≈ 100 GPUs of memory [est.]
  H100 weights, unmasked, latency: 3.1% [est.; measured-fit 3% measured; PCIe spec bound 4.7%] = 0.48 GB/GPU; 10,000 GPUs ≈ 314 GPUs of memory [est.]
  H100 weights, masked, latency: 1.4% [est.; measured-fit 1% estimated; PCIe spec bound 4.8%] = 0.21 GB/GPU; 10,000 GPUs ≈ 140 GPUs of memory [est.]
  H100 weights, masked, latency: 1% [est.; measured-fit 1% measured; PCIe spec bound 4.7%] = 0.15 GB/GPU; 10,000 GPUs ≈ 100 GPUs of memory [est.]
  H100 weights, masked, latency: 1% [est.; measured-fit 1% measured; PCIe spec bound 5.2%] = 0.15 GB/GPU; 10,000 GPUs ≈ 100 GPUs of memory [est.]
  H100 weights, masked, latency: 3.1% [est.; measured-fit 3% measured; PCIe spec bound 4.8%] = 0.48 GB/GPU; 10,000 GPUs ≈ 314 GPUs of memory [est.]
  Tesla T4 bandwidth: 1.2%–1.4% [est.] ⚠ beats the PCIe bound: honest baseline is the limit; KV unmasked no verdict (cross-GPU drift)
  Tesla T4 latency: 4.5%–7% [est.]; KV unmasked no verdict (cross-GPU drift)
Masked + partial offload: MEASURED on H100; ESTIMATED from unmasked offload in the H100, Tesla T4 runs that did not measure it.
Above that, chain spot checks (1 opening/challenge [assumed]), H100 kv bandwidth, L = 256: hiding 1.1% means guessing 86% of chains; caught with proof in ~1.2 min [est.]. Verifier: 0.33 GB/GPU-day, 1e+07 hashes [est.].
Leak if the verifier could unmask: 0.56% of the state/day; half in 124 days [est.]. Keep the mask key from the verifier.
Accuse after 82 late answers (at L = 256) in a day of 1440 [est.] (honest: 1% late [measured], ≤1 false accusation/yr across 10,000 GPUs [assumed]).
Where the verifier must sit (L = 256; farthest location where no tested attack pays) [jitter assumed]: H100 bandwidth unmasked: nowhere; H100 bandwidth masked: nowhere; H100 latency unmasked: nowhere; H100 latency masked: nowhere; Tesla T4 bandwidth masked: nowhere; Tesla T4 bandwidth unmasked: nowhere; Tesla T4 latency masked: nowhere; Tesla T4 latency unmasked: nowhere.
Dollars, hideable memory across 10,000 H100s at $2.92/GPU-h [sourced], verifier same datacentre, L = 256: large challenges up to $5.9M/yr, short challenges up to $16.1M/yr [est.]. With a 2x-transaction penalty [sourced] cheating pays unless P(caught) ≥ 50%: ~0 below the hideable share, ~1 above it.
Operator cost at 1440/day [assumed]: ≤0.01% of GPU time at L=256; up to 0.04% at L=1024 (Tesla T4, bandwidth) [est. from measured medians]. Both hold: the PRD's 0.04% (one challenge per minute, L = 1,024) is the Tesla T4 bandwidth case; ≤0.01% is L = 256.

u* per point (game):
u* = smallest timing uncertainty at which a tested attack pays (deadline = honest p99 + u). All at chain length L = 256, where partial and masked attacks were measured.
Unmasked, short challenges (latency regime, L = 256): H100 safe if timing uncertainty < 23–45 µs; H100 safe if timing uncertainty < 7–8 µs; H100 safe if timing uncertainty < 25–30 µs; Tesla T4 no verdict (the deciding cheat ran on another physical GPU, within drift); Tesla T4 safe if timing uncertainty < 8 µs.
Unmasked, large challenges (bandwidth regime, L = 256): H100 safe if timing uncertainty < 1.31–1.45 ms; H100 pays even with perfect timing (1% freed undetected); H100 pays even with perfect timing (2% freed undetected); Tesla T4 no verdict (the deciding cheat ran on another physical GPU, within drift); Tesla T4 pays even with perfect timing (1% freed undetected).
Masked (R=1), short challenges (latency regime, L = 256): H100 safe if timing uncertainty < 131–138 µs; H100 safe if timing uncertainty < 6–7 µs; H100 safe if timing uncertainty < 2–6 µs; H100 safe if timing uncertainty < 24–32 µs; Tesla T4 safe if timing uncertainty < 116–127 µs.
Masked (R=1), large challenges (bandwidth regime, L = 256): H100 safe if timing uncertainty < 1.90–2.07 ms; H100 pays even with perfect timing (1% freed undetected); H100 pays even with perfect timing (1% freed undetected); H100 safe if timing uncertainty < 0–19 µs; Tesla T4 safe if timing uncertainty < 809–844 µs.
Partial offload of masked state: MEASURED on H100, and included in the masked u* above.
In the H100, Tesla T4 runs that did not measure it, partial offload of masked state is ESTIMATED from unmasked runs, which would cut masked u* there to 6–45 µs (short) / 0 µs–1.50 ms (large).
Cost to the honest prover (L = 256): challenges take ≤0.01% of GPU time; the R=1 mask keeps up with memory bandwidth (≥2.0x).
Measured attacks bound the best attack's cost from above; a faster cheater may exist. Verdicts hold for the attacks we tested.
```
<!-- /GAME:SUMMARY -->

![Memory a cheater can free undetected vs timing uncertainty](results/game_latest.png)

**How much can a cheater hide?** A rational cheater sits just under what the check can see. Its extra time must
fit inside the honest prover's slack (honest edge − honest median, measured) plus the timing uncertainty u that
the verifier must allow for where it sits. We report three numbers per point:
- the largest *measured* offload share that fits;
- an *estimate* interpolated between (0, 0) and the measured shares. On H100 the measured shares are listed in
  the masked-offload paragraph below; on T4 the smallest measured share is 1%, so anything below that is
  interpolated, not measured;
- a *spec* upper bound: even a perfect PCIe link has to move φ·C·L lines.

The fleet figure is 10,000 GPUs × the hideable share, read as "GPUs' worth of memory" if the declared state
fills each GPU (assumed). The rule leads with the H100. On T4 large challenges the measured 1% offload runs
faster than the honest median, so the estimate there is *above* the PCIe bound (flagged ⚠). There the honest
baseline sets the limit, not PCIe.

<!-- GAME:MASKED -->
**Is masked state safe against partial offload? Measured.** Partial offload of masked state was measured on H100 at host shares 0.01%, 0.01%, 0.025%, 0.025%, 0.05%, 0.05%, 0.1%, 0.1%, 0.25%, 0.25%, 0.5%, 0.5%, 1%, 1%, 2%, 2%, 3%, 3%, 5%, 5%, 10%, 10%, 25% (results/20261205_H100_masked-partial-above-one-percent.json, results/20261205_H100_masked-partial-repeat.json, results/20261205_H100_masked-partial-small-shares.json). The masked u* and hideable shares for those points use the measurement (hideable with the verifier same datacentre: H100 kv bandwidth: 1%; H100 kv latency: 1%; H100 weights bandwidth: 1%; H100 weights latency: 1%; H100 kv bandwidth: 1%; H100 kv latency: 1%; H100 weights bandwidth: 1%; H100 weights latency: 1%; H100 kv bandwidth: 2.3%; H100 kv latency: 5.9%; H100 weights bandwidth: 1%; H100 weights latency: 3.1%; interpolated between measured shares). Still estimated from unmasked runs: Tesla T4.
<!-- /GAME:MASKED -->

**Above the hideable share: spot-check committed chains, don't recompute.** The prover commits to the state
(Merkle root) and to its per-chain results by the deadline. Afterwards the verifier opens k random chains: the L
lines with their Merkle proofs. A cheater hiding more than it can fetch in time must guess the chains it cannot
finish. We assume the share it guesses is h(φ)·(1 − hideable/φ), with h(φ) = 1 − (1−φ)^L; this is
cheater-favourable, because the cheater spends its whole time budget completing chains. One wrong opening is
**proof**. A late answer is only **statistical evidence**. The JSON gives the time to catch, the verifier's bytes
and hashes per GPU-day (an upper bound: no shared proof nodes), and the leak. Each opening reveals L lines of the
state. If the verifier could unmask, that leaks the weights a little each day, so the mask key must stay secret
from the verifier. Binding the masked state to the declared model is VCF's problem; we only quantify the leak.

**When to accuse.** The accusation threshold is the number of late answers in a GPU-day at which an honest GPU
would be accused with probability ≤ 1 / (10,000 GPUs × 365 days). That target is assumed: at most one false
accusation per fleet-year. The honest late rate is the upper Clopper–Pearson bound from the 200 raw honest
samples. With so few samples, that bound is about 3× the point estimate. More honest samples would lower the
threshold.

**Which results are too fragile to state.** A verdict is withheld when the cheat that decides it ran on a
different physical GPU from the honest edge (sharded runs), and its margin is within the drift review's
illustrative 5%-of-edge screen ([docs/DRIFT_REVIEW.md](docs/DRIFT_REVIEW.md)). This withholds T4 KV cache
unmasked in both regimes. T4 *weights* unmasked large challenges is not withheld: there the 1% offload beat
honest on the honest edge's own GPU. That points to a slow honest baseline on T4 rather than drift.

**Where must the verifier sit?** For each point, the farthest location whose assumed jitter is still below u\*.
For masked points without a masked-offload measurement (T4) we use the estimate. The jitter values are
assumptions, and they live in `rule.JITTER_MS`.

**Dollars.** The hideable share × $2.92 per H100-hour (Ornn OCPI-H100 index, 1 Oct 2026; sourced) × 8,760 h,
for 10,000 GPUs. This assumes value is proportional to memory freed, as the game does. The BIS civil penalty is
the greater of the per-violation maximum or 2× the transaction value (sourced). We could not read the
per-violation maximum, so we do not use it. For example, Applied Materials paid $252M, twice $126M (BIS,
12 Feb 2026). With a 2× penalty, cheating pays unless the chance of being caught reaches 1/2. That chance is
about 0 below the hideable share (timing cannot see it) and about 1 above it (spot checks give proof). The
penalty's size barely matters: timing decides.

**Which operator-cost number is right? Both, under different conditions.** The cost is challenges per day ×
measured honest median. At L = 256 it is ≤ 0.01% of GPU time. At L = 1,024 on T4 large challenges it is the
PRD's 0.04%. Both assume one challenge per minute.

**The game underneath** (unchanged): deadline D = honest edge + u. On each challenge the cheater answers late
or guesses, whichever is less visible. Its miss rate is a lower confidence bound and the honest late rate an
upper one. Statistics use the raw per-challenge samples. Measured attacks give upper bounds on the best
attack's cost, not guarantees: a better cheater may be faster. Every verdict holds for the attacks we tested,
under the stated assumptions.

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
- **Isolated challenges, not live-workload service levels.** Concurrent inference, secret-work eviction
  and workload-switching interference are not measured.
- **Undeclared GPUs.** The challenge checks the GPUs a prover declares. An undeclared GPU in the same server can
  lend memory over NVLink (the idle-lender case of the [peer-GPU test](docs/peer-partial-report.md)); a timing
  challenge cannot see it.
- **Faster-than-declared chips.** A faster chip answers faster, and the verifier cannot tell. Its slack becomes
  hidden capacity. Every hideable share assumes the declared GPU model.
- **Confidentiality of openings.** Spot checks reveal L lines of state per opening. For masked state this is
  safe only while the verifier cannot unmask; the design rule quantifies the leak if it can. Binding masked state
  to the declared model is VCF's problem, not ours.
- **Mutable KV cache.** A Merkle commitment is to a fixed state. A KV cache changes with every token, so
  commitments must be refreshed. Their prover cost was not measured.
- **The latency regime needs an on-site verifier.** Short-challenge u\* is tens of µs (H100, unmasked), below
  any assumed off-rack jitter. Only large challenges tolerate a verifier in the same datacentre or metro.
- **Our cheaters are the ones we built.** A better cheater may hide more, up to the PCIe spec bound and beyond it
  on NVLink-C2C (Grace) systems. On T4, hideable shares below 1% offload are interpolated, and masked offload is
  estimated from unmasked runs.
- **The hideable share depends on the machine.** H100s of the same model, with the same reported PCIe link, read
  scattered host memory at different speeds, so their crossings differ (see the
  [cross-GPU study](docs/masked-partial-report.md)). The container hides NUMA and host topology, so we cannot say
  which host property decides it.
- **Two GPUs, one direction.** The [peer-GPU test](docs/peer-partial-report.md) lends memory from one GPU to
  one other inside a 2-GPU container. A cheater with more lending GPUs, or two GPUs lending to each other (the
  "twin GPU" cheat with replicated weights), was not measured; in the symmetric case both GPUs carry both loads,
  so we expect it to hide less than the one-way busy case, but that is not measured.
- **Per-GPU masks, few pairs.** The [per-GPU mask study](docs/peer-remask-report.md) used one 2-GPU container per
  model and regime (H100 and H200, KV state, one-way lending); the slower masks (R = 4, 16) ran on another H100 pair
  in the bandwidth regime only, without a same-pair R = 1 control. B200 and repeat pairs were not measured. In the
  bandwidth regime every both-GPUs-challenged separate-mask case already failed at 1%, the smallest tested share, so
  the values below 1% are interpolated. We quote D_int, as item 4 does for busy runs. Against the standalone deadline
  D instead, the H100 bandwidth pair shows no drop (its same-mask case also fails below the smallest tested share,
  because that pair's standalone honest p99 was low) and H200's separate-mask share is larger; see the report tables. The two GPUs are challenged back to back from one host clock (alternating order), not
  hardware-synchronised. GPU 1's mask seed is GPU 0's seed XOR a constant, which makes its mask a shifted copy of
  GPU 0's; our cheater does not exploit that, but a deployment should derive each GPU's mask from an independent
  key (for example ChaCha8, which keeps up with memory: [crypto mask](docs/crypto-mask-report.md)).
- **Out of scope** (PRD and addendum §F): cryptographic commitments, real networking, matrix multiplications
  inside *f*, per-chip mask keys (beyond the two-GPU study above), detecting faster-than-assumed hardware, and
  hardware trust between jurisdictions.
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
python -m neumann.game --readme README.md        # design rule (GAME blocks); writes results/game_latest.json
python -m scripts.key_findings --readme README.md  # KEY:FINDINGS block at the top
```

Partial offload across separate GPUs (H100 by default; `--gpu H200` or `B200` also work):

```bash
modal run --detach modal_app.py::masked_partial_replicates --gpu H100 --replicates 8
modal volume get neumann-results /<group> results/masked-partial-replicates/
python -m neumann.masked_partial_replicates results/masked-partial-replicates/*/*/*.json \
    --out results/analysis/20261205_masked-partial-replicates.json
```

Partial offload to a second GPU over NVLink (2-GPU containers; idle and simultaneously challenged peer; the
second command rewarms each cheat with itself, which keeps its NVLink path warm):

```bash
modal run --detach modal_app.py::peer_partial --gpus "H100!:2,H200:2,B200:2" --replicates 2
modal run --detach modal_app.py::peer_partial --gpus "H100!:2,H200:2,B200:2" --tag warmself \
    --args "--profile h100 --mask-rounds 1 --length 256 --runs 100 --honest-runs 200 --warm self"
python -m neumann.peer_partial_report results/peer-partial --out docs/peer-partial-report.md \
    --json results/analysis/20261205_peer-partial.json
```

Per-GPU masks against peer lending (same mask, own mask converted on every read, one shared unmasked copy;
the second command tries slower masks):

```bash
modal run --detach modal_app.py::peer_partial --module neumann.peer_remask --gpus "H100!:2,H200:2" \
    --shares "0,0.01,0.02,0.05,0.1,0.2,0.5,1" --args "--profile h100 --rounds 1 --lengths 256 --runs 100 --honest-runs 200"
modal run --detach modal_app.py::peer_partial --module neumann.peer_remask --gpus "H100!:2" --regimes bandwidth \
    --tag rounds --shares "0,0.01,0.05,0.1,0.2,0.5,1" \
    --args "--profile h100 --rounds 4,16 --cases different,raw --lengths 256 --runs 100 --honest-runs 200"
python -m neumann.peer_remask_report results/peer-remask --out docs/peer-remask-report.md \
    --json results/analysis/20261205_peer-remask.json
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
neumann/kernels.cu      challenge f, mask, state readers (raw, split, compressed, masked), CUDA kernels + CPU entry points
neumann/ref.py          NumPy reference (the spec)
neumann/codec.py        lossless bf16 random-access codec + compression-ratio report
neumann/backend.py      GPU (CuPy/NVRTC) and CPU (ctypes) backends
neumann/state.py        real KV cache and weights as native bytes
neumann/methods.py      honest prover and every cheater
neumann/bench.py        correctness, then timing; writes results JSON
neumann/merge.py        merges shard results; neumann/audit.py checks coverage and raw samples
neumann/report.py       window analysis, mask window, plots, README tables
neumann/game.py         u* and hideable share per point; neumann/rule.py turns them into the design rule
neumann/redteam.py      stronger masked attacks (docs/REDTEAM.md)
neumann/masked_partial*.py  partial offload at small shares, crossing estimates, cross-GPU replicate analysis
neumann/peer_partial*.py    partial offload to a second GPU over NVLink, and its report
neumann/peer_remask*.py     per-GPU masks against peer lending, and its report
modal_app.py            Modal runners (T4 / H100 / H200 / B200); colab.ipynb: Colab runner
experiments/            ChaCha mask throughput, codec-lines experiment
scripts/                report generators, key findings, drift review, agent tooling
results/                every saved run (JSON with raw samples), plots, analyses
docs/                   PRD, addendum, build plan, reports; docs/notes/ holds the overnight hand-off notes
tests/                  reference, kernels, analyses and report generators
```

## License

[MIT](LICENSE). Code, results and documentation may be reused and extended; please cite the result files you use.
