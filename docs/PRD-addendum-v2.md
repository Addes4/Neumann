# PRD addendum v2: changes after Peter talk #2 (Fri ~22:00)

Paste this into Claude Code AFTER the original PRD. Where this file and the PRD disagree, this file wins. Everything not mentioned here stays as in the PRD.

## A. Why this changes (context for Claude Code)

- VCF looks at **inference only**. Threat example: the lab claims GPU memory holds an allowed last-gen model (weights + KV cache), but stores it compressed and runs a banned model in the freed space. KV mode stays the default.
- VCF's defence against compression is **masking**: state is stored XORed with a pseudorandom mask generated from a seed, so the stored bytes look random and can't be compressed. The mask is regenerated from the seed on every read (compute, no extra memory).
- VCF's **open problem** is mask speed: fast enough that an honest workload can unmask at HBM speed, slow enough that a cheater can't regenerate it on the spot when a challenge arrives. A masked state is still "compressible" to whoever holds the seed: the cheater's compressed form is (raw state compressed + seed). **That is the cheat we now time.**
- VCF does **not** work on enforcement or game theory. `game.py` is the half of our result they don't have.

## B. New build order

M1 → M2 → M3 → M4 → **M4b (masking, new)** → **M7 (game, with the additions in D)** → M6 → M5.

M5 (KV recompute) moves last: Peter didn't flag it. M6 (weights mode) is a rerun, so it goes before M5. M4b is small; do it tonight, not Saturday, so the results exist before the 11:00 expert feedback.

## C. Masking (new: `memchal/mask.py`, milestone M4b)

### C.1 Mask definition (must be bit-identical in numpy, torch and Triton)

- CLI: `--mask-rounds R` (default 0 = no mask, as before). Sweep R ∈ {1, 4, 16, 64}. `--mask-seed` (default fixed).
- For line i (0-based) and word k (0..15), with `M = 0xFFFFFFFF`:
  - `m = mix32(((i * 16 + k) & M) ^ seed)`
  - then repeat R − 1 times, for r = 1..R−1: `m = mix32(m ^ r)`
- `masked_lines = lines XOR mask` (int32, same shape). Same int64/uint64/uint32 rules as PRD §4.2.
- torch implementation works in chunks of 64 MB of `lines` (int64 temporaries would otherwise double/triple memory in weights mode).

### C.2 Honest path with a mask

- The honest prover holds `masked_lines` on the GPU. `honest_fused` runs **unchanged**, over `masked_lines`. y is defined over the masked state.
- New measurement `mask_throughput` (not a challenge method): time to generate the mask for the whole state on the GPU for each R. Report GB/s and the ratio to the GPU's theoretical HBM bandwidth. This is the honest workload's cost of unmasking on every read. Note in the README that a torch version is slower than a fused kernel would be, so it overstates the honest cost (a Triton mask kernel is a stretch).

### C.3 New cheat: `mask_regen_bulk`

- Between challenges the cheater keeps only: the **raw** (unmasked) `lines`, zstd-1 compressed per 4 KB block in CPU RAM, plus the seed. GPU memory freed = state_bytes.
- On challenge: decompress all blocks (as `compress_bulk`) → copy to GPU → regenerate the mask on the GPU with R rounds and XOR → `honest_fused`.
- Time = decompress + copy + mask + f. Report the four parts separately in `notes` (or extra fields).
- Must give the same y as `honest_fused` over `masked_lines`.

### C.4 Existing cheats on the masked state

- Run `compress_ratio_only` and `compress_bulk` on `masked_lines` too. Expected: ratio ≈ 1.0, i.e. masking defeats naive compression. This is the "why masking is needed" chart.

### C.5 M4b acceptance (stop and show output)

1. zstd-1 ratio on `masked_lines` < 1.01 (print it next to the unmasked ratio).
2. `mask_regen_bulk` y matches honest over the masked state, for every R.
3. A table per R: mask GB/s, % of theoretical HBM bandwidth, `mask_regen_bulk` p5, `honest_fused` p95.
4. One printed line: `Mask window on <GPU>: R in [a, b]` = the R values where the mask keeps up with HBM bandwidth (≥ 100 %) **and** `mask_regen_bulk` p5 + rtt > deadline. Print `empty` if no R satisfies both, and say which condition fails.

## D. `game.py` additions (M7)

- **Operator cost** per (state, S): `challenge_gpu_share = challenges_per_day × honest_fused median_ms / 86,400,000`. Print it as "% of GPU time spent answering challenges". Peter flagged this as open.
- **Hardware assumption**: print `assumes prover hardware = <gpu from results JSON>` above every table. Deadlines are only valid for that chip: a faster chip answers faster, and that can't be detected.
- **Mask window**: if mask results exist, print the line from C.5 item 4 and include `mask_rounds` in each cheat row.
- Add these fields to `results/game_latest.json`.

## E. JSON schema additions (PRD §5)

Add to every record: `"mask_rounds": 0`, `"mask_throughput_GBps": null`, `"mask_vs_hbm": null`. Mask-throughput records use `"method": "mask_throughput"`.

## F. Not in scope (add to PRD §1 list, and to the deck as "known limits")

- Matrix multiplications inside f (Peter's idea to force a real GPU).
- Per-chip mask keys and the "twin GPU" cheat (VCF's answer: one key per chip).
- Detecting a prover with faster hardware than assumed.
- US–China hardware trust.

## G. Wording rules (README, plots, printouts)

- Our cheaters are simple. Call results a **lower bound on what cheating costs**, never "solved".
- Say "first public measurement on real model state that we found", not "first measurement" (Singapore AI Safety Hub also works on memory challenges).
- Nothing from VCF's unpublished one-pager goes into the repo. Cite it only as "VCF, forthcoming (personal communication)".
- Every plot title and table header names the GPU.
