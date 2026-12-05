# Adversarial evaluation: redteam

Started 2026-12-05 11:19 Europe/Stockholm. No new GPU result yet.
This branch does not publish `results/latest.json` or change the README headline.
Adrian extended the cutoff to 13:15 for GPUs and 13:30 for the deliverable.

## Ideas selected in the first ten minutes

| Idea | Why it might work / limitation | Decision |
|---|---|---|
| Masked partial compression | Keep a pre-masked raw prefix, compress only the raw tail and regenerate that tail's mask on demand. Unlike partial offload, misses stay in HBM. Existing partial compression lacks the cooperative fetch path. Count prefix, compressed tail, codebooks and exceptions. | Build first. |
| Eight-lane cooperative decode | Each lane decodes four bf16 values rather than eight; fewer live values and shorter per-lane decoder dependencies may offset extra shuffles and threads. Honest must get the same layout. | Build. |
| CPU/GPU masked hybrid | Independent chains can run over already-masked host bytes while GPU decodes compressed raw bytes. The existing masked suite does not tune this hybrid. Host CPU is free under the rules, but H100 may leave little useful CPU share. | Candidate after kernel validation. |
| Pre-mask sign/mantissa payload | Store sign/mantissa already masked and regenerate only exponent-mask bits while decoding. Still needs each mask word, so likely saves XOR/repacking but not mask arithmetic. | Defer pending stronger candidates. |
| Cache decoded lines on demand | A challenge-local GPU cache can avoid repeat decoding, but random reads over a state much larger than L2 have low reuse; tags, atomics and cache storage reduce savings. A cache may not retain nonce-specific answers. | Defer. |
| Omit a tiny region and guess it is untouched | Could probabilistically pass with missing bytes, but does not always return bit-exact y, contrary to this task's correctness requirement. | Reject as a valid attack; note threat-model issue below. |
| Algebraically shortcut the hash / cancel chains | Chain seeds depend on an unknown nonce and every fetched word enters an invertible nonlinear finalizer; no exact shortcut found. XOR output alone does not permit skipping chains with known answers. | No implementation. |
| Posted-write CPU chain migration | Avoid GPU-initiated PCIe reads by queueing stalled chains to host workers. Potentially stronger offload, but persistent synchronization and host atomics are too risky for the time budget. | Defer. |
| Grace/NVLink host memory / second GPU | Could change offload costs substantially, but not the rented H100-plus-host measurement, and another GPU violates scope. | Out of scope. |

## Rules and interpretation

All built methods must use fresh unknown-until-challenge nonces, exact answers, one GPU and its host,
the existing response clock and logical resident-memory accounting. Nonce-independent preprocessing is
allowed. Tail masks must use the **global** word offset, not restart at the compressed suffix.
New kernels also need matched honest-layout measurements; improving only the cheater's layout would
overstate the protocol weakness.

The protocol claim needs a minimum forbidden memory deficit and an acceptance/failure probability.
“Any positive memory freed always misses” is not generally justified by finite samples: a sufficiently
small omitted region might never be visited, and positive timing tails already overlap. This task's
always-bit-exact rule excludes the probabilistic omission attack, not its relevance to deployment.

## Measurements

CPU validation: `python -m pytest -q tests/` passed (262 passed, 29 GPU-only skips);
the CPU quick end-to-end benchmark also passed honest/reference and bulk-decode checks.
The nine new CPU tests cover unmasked and masked suffixes, including nonzero global offsets.
GPU quick validation is running on H100, then targeted full-size measurements follow.
Quick measurements are validation only, not headline evidence.
