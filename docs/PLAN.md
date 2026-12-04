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

- **f**: C parallel chains, each L dependent reads. State = native bytes, padded to 16-byte items.
  `h0 = fmix64(nonce ^ fmix64((c+1)*φ))`; per step `i = ((h>>32)*n_items)>>32`, `(w0,w1) = x[i]`,
  `h = fmix64(fmix64(h ^ w0) ^ w1)`. `y = XOR of all chain h`. fmix64 = MurmurHash3 finalizer:
  integer-only, so CPU and GPU are bit-identical. Every byte of the read item affects h.
- **Item = 16 bytes** (one vector load; a GPU DRAM sector is 32 B, so honest reads already pay a full sector).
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
- Every timed run uses a fresh nonce and its y is compared with the honest GPU y for that nonce.
