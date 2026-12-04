# Can you fake a memory challenge?

Build brief for the Norrsken Fixathon 2026 (AI Safety, Track 1: Verifiable Compute Foundation). Submission: Saturday 5 Dec, 16:00.

## Why this exists

If labs or countries agree to limit AI compute, someone has to check what the GPUs are actually doing. The Verifiable Compute Foundation (VCF) is working on a check that needs no inspectors or hardware inside the datacenter: a **memory-state challenge**.

1. A prover claims a GPU holds some state x in its fast memory (model weights, or a KV cache) and commits to it.
2. A verifier sends a random nonce.
3. The prover must return y = f(x, nonce) before a short deadline.
4. f makes chains of random, dependent reads across x, so it's only fast if x really sits in GPU memory.

The open question, named in Petrie's FLI agenda (*Research Priorities for AI Compute Verification*, 2026): can a cheater keep x somewhere cheaper, or compressed, and still answer in time? If so, it frees GPU memory for secret work, and the check is broken.

## The question we answer

On real AI state: **how much GPU memory can a cheater free, and how much extra response time does that cost?** Then turn that into a design rule: the deadline window that separates honest provers from cheaters (per GPU, state type and challenge length), or a clear statement that no window exists and which cheat closes it.

We don't need to solve VCF's open question. We want the first fair, public measurement on real model state, plus an open tool others can extend.

## What I want at the end

1. **A benchmark tool** in this repo. It runs on a GPU (Colab T4 first, a Nebius H100 if we get one) and also in a tiny CPU mode on a laptop, so we can develop before the GPU exists.
2. **Results as JSON**, plus `results/latest.json`. Our Lovable front end reads that file, so keep its shape stable once it exists: one record per (method, parameters), with timing statistics (median, p5, p95), whether y matched the honest answer, GPU memory freed, GPU and model info, and notes.
3. **Two plots** made from real runs:
   - response time vs challenge length, one line per method, with the deadline window shaded;
   - GPU memory freed vs extra response time: the cheater's trade-off curve.
4. **A README** a VCF hardware engineer can audit in five minutes: what was measured, how, why the comparison is fair, and the limits.

## The challenge

Implement f as many parallel chains of dependent random reads over x, mixed with a hash, combined into one answer y. Chain count, chain length and state size should be adjustable. Pick the hash yourself, but it must give bit-identical results in a CPU reference implementation and on the GPU, because every method is checked against the reference.

## The state

Real model state, not synthetic data, because real state can be compressed and random data can't. Two kinds:

- the KV cache from running real text through a model;
- the model's weights.

Use a public model that needs no login (the Qwen2.5 family is fine), sized to the GPU. The state should be much larger than the GPU's L2 cache. Keep the model's native bytes: bf16 weights stay bf16 even on a T4, because the format changes how compressible they are.

## The honest prover

Make it the fastest reasonable implementation. Any slack in the honest path is time a cheater can spend, so a slow honest baseline makes the deadline window look wider than it really is. Report the fixed per-step overhead (e.g. kernel launches) so readers can judge it.

## The cheaters (the heart of the project)

Assume the cheater is smart and gets the same engineering effort as the honest path. Where it matters, build a naive and a smart version, and take the headline from the smart one. Every cheater must return exactly the honest y; otherwise it isn't a cheat, just a wrong answer.

- **Offload:** the state lives in CPU RAM. The smart version has the GPU read host memory directly (zero-copy), with no CPU round trip per step.
- **Compression:** the state is stored compressed. The smart version keeps the compressed state on the GPU and decodes what it needs on the GPU, per read. Also report compression ratios for each state type.
- **Recompute:** throw away the KV cache and rebuild it from the token IDs when challenged. It's expected to be far too slow, which makes it a sanity row.
- **Partial cheating:** keep a fraction honestly and cheat on the rest. This produces the memory-freed-vs-time curve. A smart cheater runs chains independently rather than in lockstep, so one slow read doesn't stall everything.
- **Your own ideas** for a better cheat are welcome. The stronger the cheater, the more the result is worth.

## Fairness (the one thing to protect)

A hardware expert will check this first.

- Same answer y for every method.
- Warmups, then enough timed runs with fresh nonces to report median, p5 and p95.
- The same optimisation level for honest and cheating paths.
- GPU, driver and library versions recorded with every result.
- **No made-up numbers.** Every number in the README, the plots or a printout comes from a run saved in `results/`. If something can't run, skip it and say why in the notes. Never fake it.

## Limits to state, not solve

- Results hold for the GPU we measured. On Grace systems (GH200, GB200), CPU memory sits on a 900 GB/s NVLink-C2C link instead of PCIe, which makes offloading much cheaper. Flag it, don't extrapolate.
- Network latency between verifier and prover is an assumption in the analysis (default: 0.5 ms round trip for a verifier on the same site), not something we measure.

## Out of scope

Cryptographic commitments, zero-knowledge proofs, real networking, multi-GPU, and any UI (Lovable handles that).

## How to work with me

- Start with a short plan and repo layout, then build in small steps that are each verified.
- Prove correctness (CPU reference vs GPU, honest vs every cheat) before timing anything.
- Priorities if time runs short:
  1. Correctness.
  2. Honest GPU timing.
  3. Offload cheats.
  4. Compression.
  5. The partial-cheating curve.
  6. Weights mode.
  7. An H100 run.
- **Our 23:30 go/no-go** needs honest timing on a GPU and at least one timed cheat.
- Keep the code small and readable, with no frameworks we don't need. Commit at each working checkpoint.
- Decide details yourself and note what you chose. Ask me only when a choice would change what the result means.
