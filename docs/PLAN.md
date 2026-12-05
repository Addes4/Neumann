# Build plan

## Layout

```
neumann/
  kernels.cu   one CUDA/C++ source: hash, chain walk, state readers, kernels.
               Compiled by NVRTC for the GPU and by the host C++ compiler for CPU mode,
               so the same code runs everywhere.
  ref.py       independent NumPy reference of f (the spec). Every method is checked against it.
  backend.py   GPU backend (CuPy RawModule, raw device/pinned-host pointers) and CPU backend (ctypes).
  state.py     real model state as native bytes: KV cache from real text, and bf16 weights.
  codec.py     lossless bf16 random-access codec (exponent coding) + compression-ratio report.
  methods.py   honest prover and every cheater.
  bench.py     CLI: correctness first, then timing; writes results/<run>.json and results/latest.json.
  report.py    deadline-window analysis + the two plots, from saved results only.
modal_app.py   runs bench.py on a Modal T4 / H100.
tests/         reference vs compiled kernel, codec round trip.
```

## Decisions (and why)

- **f**: C parallel chains, each L dependent reads. State = native bytes, padded to whole 64-byte lines.
  `h0 = fmix64(nonce ^ fmix64((c+1)*φ))`; per step `i = (h * n_lines) >> 64` (high half of the 128-bit
  product, so every line gets an equal share of hash values), then `h = fmix64(h ^ w)` for each of the
  line's 8 u64 words. `y = XOR of all chain h`. fmix64 = MurmurHash3 finalizer: integer-only, so NumPy,
  C++ and CUDA are bit-identical. Every byte of the line affects h.
- **Line = 64 bytes = 16 x 32-bit words** (PRD addendum v2 defines the mask per "line i, word k = 0..15").
  `--item-bytes 16` is kept for comparison; the go/no-go run used 16-byte items.
- **Mask** (addendum C.1): word g gets `m = mix32(g ^ seed)`, then `m = mix32(m ^ r)` for r = 1..R-1;
  mix32 = MurmurHash3 fmix32 (the addendum names mix32 without defining it). g wraps mod 2^32, so the mask
  repeats every 16 GiB of state (our largest state, H100 weights, is 15.2 GB).
- **Mask cheats**: `mask_regen_bulk` as specified (zstd-1 per 4 KB block in CPU RAM + seed; decompress, copy,
  mask, f; parts timed separately) and `mask_regen_perread` (our addition, the smart version: raw state
  compressed on the GPU + seed, mask regenerated only for the words each read touches).
- **Not built here**: game.py, operator cost, game_latest.json (a colleague owns M7). results/latest.json keeps
  stable per-record keys (report.RECORD_KEYS) for it.
- **Response time** = host wall clock from nonce to y in host memory (kernel launch + run + 8-byte copy).
  Prep that doesn't depend on the nonce (zeroing the output word) happens before the clock starts, for every method.
- **Honest prover** = one kernel, one thread per chain, whole chain in registers, L2-only loads. No per-step launches.
  Fixed overhead is reported as the honest time at L = 0.
- **Chains (C)** decides the regime: few chains → latency-bound; GPU-filling chains → bandwidth-bound. We sweep L at a
  fixed C and record C in every record.
- **Compression**: the smart cheater stores bf16 as 8 raw sign+mantissa bits plus a 4-bit exponent code from a per-block
  15-entry codebook (escape → small hash table). Fixed 12 bytes per 16-byte item, so any item decodes from a single read.
  We also report generic codecs (zlib, lzma, zstd, lz4) and the exponent-entropy bound so readers can see what is left
  on the table.
- **Partial cheating**: first fraction p of items honest on the GPU, rest cheated. Two layouts: one chain per thread
  (lanes in a warp move in lockstep) and one chain per warp (chains independent).
- **Extra cheats**: bulk swap-in (copy all of x over PCIe at challenge time), bulk GPU decompress, and CPU compute
  (the host computes f itself from RAM).
- Every timed run uses a fresh nonce. Every cheater run is paired with an honest run on the same nonce (y
  compared, both timed, order alternated), so drift between measurements cancels in the paired difference.
- **Launch config**: block size shrinks (256 -> 32) until every SM has work, the same rule for every method.
- **Smart CPU cheat**: each thread interleaves up to 32 chains with prefetch (many misses in flight per core).
- **Hybrid cheat**: y is an XOR of chains, so a share of chains can run on the host CPU while the GPU runs a
  cheating kernel on the rest; the share is autotuned per (C, L).
- **Window**: honest edge = honest p99 (200 runs), cheater edge = p5; a window exists for network
  uncertainty u if the gap exceeds u (u = 0, 0.05, 0.5 ms). Regime (latency/bandwidth) is tagged per point.
- **Calibration**: `gather_ceiling` does the same C x L random line reads with independent addresses: the GPU's
  random-read ceiling, to show how close the honest kernel is to the hardware.
- **Thread layouts (stride)**: 1 = one chain per thread; 4 = four lanes per chain fetch each 64-byte line as one
  coalesced request and share it by warp shuffle (raw and split readers, 64-byte lines); 32 = one chain per warp.
  Honest, zero-copy and partial offload are measured in the layouts that apply; the honest edge uses the fastest.
  Added after the first full T4 run showed per-thread zero-copy (four 16-byte PCIe reads per line) losing to naive
  offload.
- **Rewarm**: every timed run starts after >= 20 ms of untimed honest GPU work. A quick T4 sweep showed honest runs
  paired after GPU-idle cheats (cpu_compute, offload_naive, mask_regen_bulk) at ~2x their normal time (GPU
  downclocking). The window edges were not affected (honest's own runs are back to back); paired differences were.
  report.analysis.honest_drift tracks how far paired honest runs are from the honest records.
- **Masked codec ratio** on a contiguous 64 MiB sample: on masked bytes almost every value is an exception, so the
  full encode is ~9x the state size.
- **Extra time** = cheater median - fastest honest median at the same point. With 5 ms rewarm, a T4 quick run still
  showed paired honest runs 1.1-1.7x slow after naive offload (long GPU idle) and 1.3-1.5x after power-heavy kernels
  at fill (70 W cap), so the paired difference is kept as a secondary number only.
- **Overnight timing repair**: alternative honest layouts are recognised by method name, not object identity,
  so they get the honest sample budget. Duplicate measurements of one layout use the designated honest shard
  (adequately sampled if available), not the fastest physical GPU. Full shard configs and completion state are
  preserved in merges; `neumann.audit` checks expected coverage.
- **Cooperative compression candidate**: four lanes each decode eight bf16 values (one quarter of a line),
  optionally regenerate that quarter's mask, then use the existing cooperative hash kernel. Scalar decode
  remains in the sweep. New method names distinguish the representation from the layout so comparisons can
  show whether the extra engineering helps; GPU tests include partial warps and per-chain outputs.
- **State identity**: new runs hash the native source-state bytes with SHA-256, outside the timed region, rather
  than assuming that matching model/configuration proves byte identity across processes. Masked challenges
  retain the source-state hash and identify their mask parameters separately.
- **Full-run integrity**: persist the planned shard set before GPU launch. Publication requires matching
  states/configuration, completed statuses, full record coverage and correctness. Legacy or restricted
  groups stay available but cannot silently become the front-end headline.
- **Auditable samples**: retain timed nonces, answers, response/paired timings and match flags; preparation,
  rewarm, formatting and persistence remain outside response timing. Audit the saved quantiles against
  these samples.
- **Mask ILP**: advance four independent mask words together in one rounds loop. Use the same helper for
  the cooperative attacker and generation, bulk masking and streaming unmask, rather than optimising
  only one side of the comparison. Preserve scalar reference code and test tails/index wrapping.
