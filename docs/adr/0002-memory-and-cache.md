# 0002 — Owned f32 weights and transactional KV cache

Status: Proposed. Date: 2026-09-07.

## Context

The source checkpoint uses BF16, while the initial arithmetic path is f32.
Generation must reuse memory and preserve a valid committed prefix after failure.

## Decision

Validate checkpoint bytes before converting into owned f32 buffers. Preserve
checkpoint weight orientation and share tied embeddings. File inspection and
weight materialization are distinct stages. File mapping requires an immutable
backing-file policy; use owned reads when that contract cannot be guaranteed.

Sessions own initialized f32 KV buffers in separate K/V arrays with logical shape
`[layer,capacity,kv_head,head_dim]`. A forward call writes into uncommitted suffix
positions and advances global length only when every layer and output projection
succeed. Sessions own preallocated scratch and explicitly track a pending emitted
token. See the [state contract](../design/05-api-and-state.md).

## Alternatives and consequences

Converting BF16 at every access saves resident weight memory but complicates the
first kernels. A BF16 cache halves capacity bytes but introduces conversion and
precision differences early. Updating length once per layer makes failures
ambiguous; copying the entire cache for rollback is prohibitively expensive.

The chosen f32 cache needs 448 MiB at capacity 2,048 for the initial model snapshot.
Uncommitted values need not be zeroed on failure because readers cannot access
them. Scratch/logits are invalid after a failed call and must be recomputed.

## Evidence and revisit trigger

Require cached/full-prefix parity, failure injection between layers, retry parity,
memory-plan overflow tests, and zero successful decode allocations after setup.
Revisit storage dtype and layout after profiling; revisit commit/completion rules
before introducing asynchronous GPU execution or multiple devices.
