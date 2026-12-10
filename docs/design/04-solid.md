# SOLID applied to a Rust numerical engine

SOLID is useful here as a test of boundaries and contracts. Rust's ownership,
composition, modules, enums, and traits supply the mechanisms; class inheritance
is not required. These are project design choices, not claims that Rust enforces
all five principles automatically.

## S — Single responsibility

A component should have a coherent reason to change. “Small” alone does not mean
single responsibility, and one method per struct would fragment this engine.

| Component | Reason to change | Responsibility kept elsewhere |
|---|---|---|
| Safetensors parser | Format validation rules | Qwen layer names |
| Qwen weight resolver | Expected model schema | File byte parsing |
| Kernel | Numerical algorithm/layout | Tokenization, stop conditions |
| Cache | Storage and valid-position invariants | Choosing a next token |
| Sampler | Distribution/selection policy | Computing logits |
| Session | Coordinating request lifecycle | Individual norm or attention math |
| CLI | Arguments and text presentation | Model construction internals |

A session can coordinate several collaborators while retaining one responsibility:
request lifecycle. It becomes overloaded when it also parses safetensors, writes
SIMD intrinsics, or implements BPE merging. Keep `engine` as the composition point
for loading and assembling collaborators.

Review question: if the checkpoint container format changes, can the Qwen forward
pass stay untouched? If not, file parsing and model semantics are coupled.

## O — Open for extension, closed to unnecessary modification

The important stable boundary is an operation's meaning. Adding an AVX2 GEMV
should not require rewriting attention layer order or sampling. The new kernel
enters through a facade and passes the same conformance suite.

Do not interpret this principle as “never edit existing code.” A new built-in
sampler can reasonably add an enum variant and match arm. A scalar-only first
release can call free functions through `kernel::gemv`. Introduce an operation
trait or dispatch table when a second implementation needs substitution.

Proposed evolution:

```text
Qwen forward -> kernel::gemv -> scalar::gemv
                           -> selected CPU GEMV implementation, later
```

Only the selection boundary should need modification for a new compatible CPU
implementation. New GPU storage semantics require a more substantial design
change; trying to hide them in the host-slice API is not successful extensibility.

Review question: can the optimized implementation be added and tested without
putting hardware checks in `qwen3.rs`?

## L — Liskov substitution

Implementations claiming one contract must preserve its preconditions,
postconditions, and failure behavior. A matching Rust signature is necessary
but insufficient.

Example CPU GEMV contract:

- Accept validated row-major `[out,in]` weights, `[in]` input, and `[out]` output.
- Support valid non-vector-width dimensions and ordinary f32 alignment.
- Overwrite output fully; do not depend on its previous contents.
- Do not mutate weights or input; do not allocate in steady-state execution.
- Return shape errors before output mutation; follow the documented numeric policy.
- Produce results within the declared floating-point tolerance for finite fixtures.

An AVX2 path that assumes the input length is divisible by eight violates this
contract unless its wrapper handles the remainder. An implementation that needs
32-byte alignment cannot expose the same safe facade without an adaptation or
checked fallback. A GPU backend that returns before output is usable is not a
substitute for a synchronous CPU function unless the contract includes completion.

Quantization intentionally changes numerical error. Use a separate documented
quality/capability contract rather than claiming bitwise f32 substitution.
Greedy output equality can fail near tied logits even when two valid kernels
meet numerical tolerance; inspect margins as well as token IDs.

Review question: does the shared conformance suite run unchanged against every
implementation advertising this operation and dtype?

## I — Interface segregation

An interface should expose the operations its consumer needs. A parser should
not implement `sample()`, and a CPU GEMV implementation should not implement
`all_reduce()` returning `Unsupported` merely to satisfy a universal trait.

Start with free functions. If CPU implementations need an explicit trait, keep
it focused. This illustrative contract is deliberately CPU-specific:

```rust,ignore
pub(crate) trait CpuLinear {
    fn gemv(
        &self,
        weight: MatrixRef<'_>,
        input: &[f32],
        output: &mut [f32],
    ) -> Result<()>;
}
```

Do not turn every arithmetic operation into a separate boxed object. Cohesive
families such as linear projections or normalization can share a contract when
call sites benefit. On GPU, execution may fuse several operations; design focused
contracts around meaningful execution units and their shared semantics rather
than insisting on the CPU's smallest primitive boundaries.

Review question: is an implementer forced to invent meaningless methods or
runtime errors for functionality its users never ask of it?

## D — Dependency inversion

Model layer order is policy; AVX intrinsics, CUDA launches, and file access are
implementation details. Model policy should depend on a stable numerical
boundary, while construction selects the implementation.

In the baseline single crate, a private `kernel` facade supplies this boundary
without requiring traits. During workspace extraction, model and backend crates
both depend on focused contracts; runtime construction connects them. Do not put
`Session` in a supposedly foundational crate that then imports concrete models.

For testing, inject only useful variation: an operation implementation for parity,
seeded sampler state, a tensor inventory for tiny fixtures, or a token sink.
Ordinary constructors and arguments are dependency injection. A registry, service
locator, or global backend singleton would hide dependencies and complicate tests.

Review question: can a tiny in-memory model run without a filesystem, terminal,
network, or global mutable service?

## Practical review checklist

1. State the component's responsibility in one sentence.
2. Locate the owner of each large allocation and each mutable state variable.
3. List supported input shapes, layouts, dtypes, and failure semantics.
4. Check the dependency direction against the module table.
5. Require evidence before adding a trait: a real second implementation, a useful
   substitution seam, or an independently necessary external contract.
6. Verify a proposed abstraction preserves visibility of expensive allocations,
   copies, synchronization, and device transfers.

The outcome should be a model you can read from top to bottom, replaceable kernels,
and state that remains explainable under failure. More layers of abstraction are
not an acceptance criterion.
