# Three-person workflow

Three people accelerate independent investigation and testing, but only if the
team avoids permanent knowledge silos. Everyone should be capable of explaining
the full forward pass and debugging an intermediate activation.

## Weekly cadence

### Start of week: choose one correctness gate

Examples: tokenizer parity, one-layer parity, cached-decode parity, AVX2 GEMV
parity. Break it into no more than three independently reviewable work streams.

### During the week

- Keep PRs small enough to review in under an hour.
- Pair on the first implementation of every mathematically subtle operation.
- Commit fixture generators before or with the Rust implementation.
- Require shape annotations in reviews.
- Record surprising decisions in an ADR, not only in chat.

### End of week: integration session

Run the full correctness suite together, inspect one profiler/benchmark result,
and have someone who did not author a component explain it. Decide whether the
phase exit gate is actually satisfied.

## Rotating roles

Rotate every one or two weeks:

| Role | Responsibilities |
|---|---|
| Model/reference | math notes, PyTorch fixtures, tolerance analysis |
| Runtime/data | Rust APIs, loader, tokenizer, cache, model orchestration |
| Verification/performance | tests, malformed inputs, benchmarks, profiling, docs |

During SIMD/GPU phases, the runtime role becomes kernel/backend work, while the
other two preserve reference and measurement independence. Rotation ensures all
three learn numerical, systems, and verification skills.

## Suggested split by phase

### Foundations

- Person A: Rust ownership/slices/error handling exercises.
- Person B: NumPy operation notebooks and shape derivations.
- Person C: run reference engines and define reproducible environment/fixtures.
- Then review and redo one another's exercises.

### Loader/tokenizer/model baseline

- Person A: strict safetensors loader.
- Person B: BPE/chat formatting and differential corpus.
- Person C: scalar kernels and PyTorch intermediate fixtures.
- Integrate only when each component has independent tests.

### KV cache and generation

- Person A: prefill/decode session state and cache invariants.
- Person B: sampler/detokenization and official behavior comparison.
- Person C: cached-versus-uncached fixtures, allocation and memory tests.

### CPU optimization

- Person A: layout/packing and GEMV/GEMM variants.
- Person B: thread scheduling and scaling.
- Person C: profiler methodology, SIMD parity, and benchmark manifests.
- Rotate ownership before the second kernel family.

### GPU/multi-GPU

- Person A: CUDA runtime/storage/stream lifecycle.
- Person B: kernels and CPU/PyTorch differential tests.
- Person C: device timing, transfers, collectives, and failure tests.
- Nobody begins collectives until all can explain the single-GPU memory model.

## Pull-request checklist

- What invariant or milestone does this change establish?
- Are shapes/dtypes/layouts explicit at the changed boundaries?
- What independent reference proves correctness?
- Are malformed/boundary inputs tested?
- Does new unsafe code state and enforce its safety contract?
- Does hot-path code allocate, copy, transpose, log, or lock unexpectedly?
- If performance-related, where are profiler and before/after results?
- Are docs/ADRs updated when a durable decision changed?

## Branching and ownership

Prefer short-lived feature branches and mandatory review by one teammate. Use a
`CODEOWNERS`-style convention only to require knowledgeable review, never to make
one person the permanent owner of “the math” or “the Rust.” Tag releases at major
correctness gates so performance changes can always be compared to a known-good
baseline.

Suggested tags:

```text
v0.0-reference-fixtures
v0.1-correct-cpu
v0.2-fast-cpu
v0.3-quantized-cpu
v0.4-cuda-single-gpu
v0.5-multi-gpu-experimental
```

## Team learning rule

Every research task produces one of:

- an executable fixture/notebook;
- a tested small Rust exercise;
- a one-page design note with equations and shapes;
- an ADR with measured alternatives.

Reading without a concrete artifact is background activity, not completion of a
roadmap milestone.
