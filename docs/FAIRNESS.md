# Fairness review

This is a review of what the harness actually measures, not a security proof.
Final experiment status and source filenames are in [notes/MORNING.md](notes/MORNING.md).

## Fixed during the overnight run

- **Honest-layout sampling:** an alternative layout is a separate Python object. Object identity had classified
  it as a cheater, reducing its requested sample count and pairing it with the original honest layout.
  Method identity now determines the sampling policy; regression tests cover both honest and cheating paths.
- **Duplicate honest baselines:** merging partial shards introduced repeated honest measurements from other
  physical GPUs. The analysis now selects the designated honest shard for a layout, preferring sufficient
  samples, rather than choosing the luckiest duplicate. Different layouts still compete on their edge time.
- **Correctness gates:** failed bulk decode and masked-state checks now stop the corresponding timing path.
  Every timed cheat still has prechecks and per-nonce honest comparisons.
- **Silent interruptions:** old JSONs could contain no errors even when the process stopped midway through
  a shard. New JSONs carry completion state; `neumann.audit` independently checks expected records.
  Modal now propagates failed benchmark subprocesses. JSON saves use an atomic rename.
- **Repair integrity:** replacement merges explicitly replace whole named shards, not append stale and new
  records together. Each shard retains its config and completion state. H100/repair pulls can opt out of
  changing `results/latest.json`.
- **Missing whole shards:** new sweeps persist their exact launch manifest before any GPU starts. Group
  audits check the complete planned shard set, requested states, source commit and completion. Partial,
  legacy, incompatible and restricted groups cannot automatically replace `latest.json`.
- **Challenge compatibility:** raw state hashes and mask seeds are checked before combining rows. Known
  mismatches block windows/budgets rather than merely adding a warning next to a misleading headline.
- **Memory-saving eligibility:** methods that free zero or negative bytes cannot set memory-freeing attack
  edges or negative cheat budgets.
- **Median versus tail baseline:** median extra time uses the fastest honest median; deadline windows use
  the best honest tail edge. These are allowed to be different layouts, and source layouts are recorded.
- **Cache identity:** the cache key now includes layout version and micro-batch size, and cached metadata is
  checked against the requested build configuration. New builds record KV token hash and model revision
  when exposed by the loader; the final runs' revision fields are unknown, so source-byte hashes identify inputs.
- **Smoke reliability:** GPU compilation errors are no longer caught as “no GPU” skips. Modal smoke requires
  an actual GPU and propagates test failure status.
- **Host workers:** new bulk mask rows record an explicit zstd decompression worker count, matched to the
  CPU backend's requested thread count rather than an unrecorded auto-worker policy.
- **Masked attacks:** new experiments include CPU computation and zero-copy reads over already-masked host
  bytes, as well as GPU-resident compressed bulk decode+mask. The strongest tested attack must be considered;
  regeneration-only rows do not establish a defence against offload.
- **Interpretation:** the addendum's requested phrase “lower bound on what cheating costs” reverses the
  mathematical implication. Finding a working attack bounds the *minimum possible* cost from above.
  Report generation and README now say observed attack costs, not security lower bounds. This deliberately
  corrects wording, not measurements. Any optimal-cost interpretation is conditional on the benchmark's
  logical-memory/free-eviction resource model, not a measurement of physically evicting a secret workload.

## Deliberate choices, not bugs

- The challenge and independent NumPy reference use exactly the same state bytes and nonce within each
  correctness comparison. The compiled CPU and GPU share implementation source; the NumPy reference does not.
- Nonce-independent setup is outside the response clock for all methods. State-dependent answer computation
  remains inside. Bulk methods preallocate destination memory, explicitly favouring the cheater.
- The harness holds several methods' buffers for comparison. Reported memory savings count a method's logical
  persistent state, not total harness allocation. Extra VRAM needed while answering is reported separately.
- Host RAM and CPU work are unpriced. Hybrids exploit this by computing independent chains on the CPU.
- Alternating paired order mitigates order effects. Rewarm mitigates idle downclocking, but neither makes
  physical GPUs or clocks identical.
- Full cheats mean “no raw honest fraction retained,” not “all state bytes freed.” Partial budgets are
  reported separately. A compressed+offloaded layout counts as a full cheat under this definition.
- The mask-throughput measurement is compute-only generation; stream-unmask is a separate measurement.
  Comparison to theoretical memory bandwidth is a necessary screen, not proof that an inference kernel can
  sustain that rate after fusion and resource contention.

## Remaining limits to disclose

- Cross-shard headline edges can compare different physical GPUs; UUID and drift are recorded. Paired
  differences are within-device, but affected by preceding work and power management.
- Tail quantiles from the recorded sample counts have substantial uncertainty. The benchmark does not
  establish production false-accept/reject probabilities.
- Choosing the best layout and tuned CPU share on limited samples can introduce selection noise.
  Hybrid tuning uses separate trial nonces, but is still a small scan rather than an exhaustive optimum.
- The bandwidth/latency labels are chain-count regimes, not measured bottleneck diagnoses. Hash arithmetic,
  register use and dependent accesses can matter as much as memory bandwidth.
- Bulk destination memory must become available at challenge time; eviction of secret work is not charged.
  A measured “memory freed” row is not a promise that this memory remains free during a response.
- Cached state is reused by versioned configuration. Historical shards do not record a state-content hash, so there
  is no independent byte-identity proof across processes beyond the deterministic build/configuration.
- Hardware, model, state size and transport matter. PCIe measurements do not imply Grace/NVLink-C2C results.
  Verifier networking, trusted commitments and stronger/adaptive attacks remain outside this harness.

## Final validation status

- Main-harness CPU tests, required-GPU smoke, T4/H100 candidate quicks and every-round mask quicks passed.
- Both complete replacement sweeps pass manifest/coverage, correctness, source-byte identity and saved-sample
  audits. README/H100 tables and plots come from those immutable saved runs.
- Both independent source reviews are complete. Drift sensitivity is documented in
  [DRIFT_REVIEW.md](DRIFT_REVIEW.md), without adjusting the measured times.
- The additional `codec_lines` prototype is **not GPU validated**. Its isolated Modal container failed
  during startup with `ModuleNotFoundError: No module named 'modal_app'`; Adrian stopped the restart loop.
  It contributes no headline measurements and was not retried or fixed during wrap-up.
