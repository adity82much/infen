# System design

## Scope and operating envelope

The first release is an in-process Rust library with a synchronous command-line
frontend. It loads a local Qwen3-0.6B checkpoint, formats and tokenizes one prompt,
executes the model on CPU, and streams generated text. Batch size is one; initial
context tests use 512 positions, expanding to 2,048. Capacity includes prompt
tokens and subsequently consumed generated tokens.

Use scalar f32 computation with BF16 checkpoint values explicitly converted to
owned f32 weights at construction. Keep a full-prefix recomputation path as a
test oracle while building cached generation. Tokenization, numerical kernels,
and model execution are implemented in Rust; Python is only a reference tool.

Required properties are testable: validated input files, exact tokenizer parity
on the fixture corpus, numerical parity within declared tolerances, cached and
uncached agreement, deterministic greedy behavior, and no heap allocation in a
successful steady-state model decode call after preparation. Output formatting
and user callbacks are measured separately from that core allocation contract.

No database, network service, async runtime, or distributed coordination is
required for this release. The checkpoint is the durable model artifact; a
session's cache is disposable process memory.

## Components and dependency flow

Arrows below mean “depends on/calls,” not ownership or data transfer.

```mermaid
flowchart TD
    CLI[CLI: arguments and output] --> Engine[Engine: construction]
    CLI --> Session[Session: generation policy and state]
    Engine --> Loader[Loader: named validated tensor bytes]
    Engine --> Model[Qwen model: weights and forward sequence]
    Engine --> Tokenizer[Tokenizer and chat formatter]
    Session --> Model
    Session --> Tokenizer
    Session --> Sampler[Sampler]
    Session --> Cache[KV cache]
    Session --> Scratch[Scratch buffers]
    Model --> Kernel[Kernel facade]
    Model --> Cache
    Model --> Scratch
    Kernel --> Scalar[Scalar functions]
    Kernel -. later .-> SIMD[CPU dispatch and SIMD]
```

All components may use the small foundational `config`, `dtype`, `tensor`, and
`error` modules where necessary. These foundations must not import the engine,
session, CLI, or concrete execution backends. The model gets validated weights,
not a path or JSON file. Kernels get buffers and dimensions, not a model name.

## Load and preparation path

1. CLI accepts a local directory, prompt or chat input, capacity, and generation
   options. It invokes library constructors rather than coordinating tensors.
2. Read `config.json` into a raw deserialized type. Convert it into validated
   `ModelConfig`: positive dimensions, supported architecture and dtype, even
   head width for RoPE, divisible query/KV head counts, finite positive epsilon
   and RoPE base, supported positional scheme, and checked size calculations.
   Reject unsupported semantic variants such as enabled sliding-window attention.
3. Inspect the safetensors artifact. Bound header size before allocating;
   validate metadata types, byte ranges, products, and dtypes. The baseline may
   support one file and explicitly reject sharded layouts; add indexed shards
   as a separate, tested feature before claiming support for them.
4. `model::weights` resolves required Qwen names and exact shapes against the
   validated tensor inventory. `engine` coordinates this with the loader.
5. Convert each tensor into its final f32 allocation, one tensor at a time.
   Share the embedding allocation with the tied output projection. Do not retain
   both converted and duplicate transposed copies by default.
6. Load tokenizer assets and the supported chat-template behavior. Validate
   special IDs against the model vocabulary and record asset hashes.
7. Publish `Engine` only after all construction succeeds. Drop temporary storage
   automatically on error. Release file mappings after conversion when unused.
8. Session construction checks the memory plan and reserves cache, scratch,
   history, logits, and sampler workspace before running a prompt.

The loader's inspection stage can avoid bulk tensor copies; the f32 materializing
stage intentionally allocates and converts. These are separate milestones, not
a promise that the entire f32 engine is zero-copy.

Safetensors stores a header followed by tensor data with offsets relative to
that data region. Validate against the complete format contract, including
non-overlapping ranges and complete buffer coverage, rather than assuming a
valid JSON header proves a valid checkpoint.
See the [official format description](https://github.com/huggingface/safetensors#format).

## Forward execution and shapes

Read dimensions from validated config; the current checkpoint snapshot has
`D=1024`, `I=3072`, `L=28`, `Hq=16`, `Hkv=8`, `Dh=128`, and `V=151936`.
In particular, `Hq * Dh = 2048`, which differs from `D`.
These values are checked against the [official Qwen config](https://huggingface.co/Qwen/Qwen3-0.6B/raw/main/config.json).

Use row-major linear weights `[out, in]` and compute `Y = X W^T`. For a chunk
of `T` input positions the model performs:

| Operation | Output shape | Invariant |
|---|---|---|
| Embedding lookup | `[T,D]` | Each token ID is below `V` |
| Input RMSNorm | `[T,D]` | Norm width is `D` |
| Q / K / V projections | `[T,Hq,Dh]` / two `[T,Hkv,Dh]` | Q width is not assumed equal to `D` |
| Per-head Q/K RMSNorm | Same Q/K shapes | Norm width is `Dh` |
| RoPE on Q/K | Same Q/K shapes | Absolute positions and pairing match fixtures |
| Cache write | Per-layer new K/V positions | Store rotated K and unrotated V |
| Causal GQA | `[T,Hq,Dh]` | KV head is `query_head / (Hq/Hkv)` |
| Output projection, residual | `[T,D]` | Weight shape `[D,Hq*Dh]` |
| Post-attention RMSNorm | `[T,D]` | Residual input preserved |
| Gate and up projections | Two `[T,I]` | Apply `SiLU(gate) * up` |
| Down projection, residual | `[T,D]` | Weight shape `[D,I]` |
| Final norm, output projection | Production: `[V]` | Only final position needs logits |

For each chunk query at local index `i` starting at absolute position `p`, allow
keys only at positions `j <= p+i`. Masking must still apply when all chunk K/V
values have already been written. Divide attention scores by `sqrt(Dh)`.
See [Qwen anatomy](../resources/03-qwen3-anatomy.md) for the equations.

Production prefill can evaluate attention one query row at a time using a
capacity-sized score buffer. That still computes exact causal attention without
storing all `[Hq,T,T]` scores. Reference/debug code may materialize tiny matrices.
Compute all-position `[T,V]` logits only when an explicit fixture comparison
needs them; it is unnecessary for ordinary generation.

## Model weight schema

Use the following expected Hugging Face naming schema for the Qwen resolver,
then verify the inventory against the pinned artifact before accepting it. For
layer `i`, `prefix = model.layers.{i}`. Shapes use the symbols defined above.

| Expected name | Shape |
|---|---|
| `model.embed_tokens.weight` | `[V,D]` |
| `{prefix}.input_layernorm.weight` | `[D]` |
| `{prefix}.self_attn.q_proj.weight` | `[Hq*Dh,D]` |
| `{prefix}.self_attn.k_proj.weight` | `[Hkv*Dh,D]` |
| `{prefix}.self_attn.v_proj.weight` | `[Hkv*Dh,D]` |
| `{prefix}.self_attn.q_norm.weight` | `[Dh]` |
| `{prefix}.self_attn.k_norm.weight` | `[Dh]` |
| `{prefix}.self_attn.o_proj.weight` | `[D,Hq*Dh]` |
| `{prefix}.post_attention_layernorm.weight` | `[D]` |
| `{prefix}.mlp.gate_proj.weight` | `[I,D]` |
| `{prefix}.mlp.up_proj.weight` | `[I,D]` |
| `{prefix}.mlp.down_proj.weight` | `[D,I]` |
| `model.norm.weight` | `[D]` |

For the tied baseline, the output head references `model.embed_tokens.weight`;
do not require a separate `lm_head.weight` tensor. If an artifact includes it,
validate shape and equality to the tied embedding before accepting it as a
redundant alias. Reject an untied configuration until deliberately implemented.
Reject unexpected model tensors by default with their names and an explanation;
format metadata is handled separately. No missing projection is randomly
initialized and no unexpected bias is silently discarded.

Represent weights with typed fields such as `QwenWeights { embedding, layers,
final_norm }` and `LayerWeights` containing norm/projection fields. A name map is
useful during loading; the forward loop should use resolved fields without string
lookups. Layer count and each field's shape are construction invariants.

## Ownership and memory budget

```text
Engine
  owns immutable Qwen weights + validated config + tokenizer
Session<'engine>
  borrows Engine
  owns KV cache + scratch + logits + token history + sampler/RNG + text decoder
One forward call
  borrows weights immutably and session buffers exclusively
```

Start with `Session<'engine>` borrowing an engine. If sessions later need
independent lifetimes across worker threads, consider `Arc<Engine>` after
checking its fields are thread-safe. The KV cache is never shared across mutable
sessions. CPU kernels should complete before their borrowed buffers are reused.

For f32 K and V and capacity `C`:

```text
KV bytes = L * 2 * C * Hkv * Dh * size_of::<f32>()
         = C * 229376 bytes for the configuration above
C = 2048 -> 469762048 bytes = 448 MiB
```

The 224 MiB estimate in the anatomy guide describes BF16 cache storage, not this
initial f32 cache. Compute the actual plan using dtype, checked multiplication,
and allocation overhead; do not hard-code either number as a universal budget.

Budget weights by summing unique tensor element counts times four bytes, including
norms and excluding a second tied embedding. Add KV, token history, sampler
workspace, tokenizer tables, and the maximum simultaneously live scratch buffers.
Account separately for source mappings/page residency during conversion.

Scratch includes residual/hidden rows, normalized rows, Q/K/V, attention output,
gate/up intermediates, a reusable score row, and final logits. Record a liveness
table before reusing buffers: an input may be overwritten only after its last
consumer. Allocate for a configured maximum prefill chunk size, which may be
smaller than cache capacity. Report estimated memory before allocation and
measure peak RSS; allocator success alone cannot guarantee future resident memory.

## Failure and observability

Configuration, file, shape, capacity, token, numeric, and output errors are typed
and carry context. Expected input failures do not panic. Reject NaN logits and
invalid sampling settings; never silently emit token zero on failure.

Cache length commits only after every layer succeeds. An output callback can
fail after token selection and state advancement; its error reports that the
token was consumed by the output path, so retrying must not resample it. Details
are in the [session contract](05-api-and-state.md).

Measure load/convert, tokenization, prefill, first sample, each decode call,
sampling, detokenization, and output separately. Put generated text on stdout
and diagnostics on stderr. Model hashes and hardware belong in benchmark
metadata. Intermediate tensors are opt-in debug artifacts; avoid logging prompts
or complete activations during normal execution.

## Evolution after the CPU release

| Phase | Design change | Proof required |
|---|---|---|
| SIMD | Select CPU function table once during initialization | Same shape/error contracts and tail tests |
| Threads | Persistent pool, disjoint output rows/heads | No aliasing, bounded tasks, measured scaling |
| Quantization | Explicit packed weight type and pack metadata | Dequantization parity and quality bounds |
| CUDA | Device buffers, execution context, transfer and synchronization APIs | CPU/GPU intermediate parity and device event timing |
| Multiple GPUs | Layer partition first; explicit boundary transfers | Correct positions and coordinated failure across devices |
| Serving | Per-request sessions, admission control, scheduling | Isolation, cancellation, backpressure and memory limits |

GPU design must not expose device storage as `&[f32]`. A future generic Qwen
orchestrator can operate through associated storage types and focused linear,
normalization, attention, and transfer contracts. It must pass explicit execution
context and dependencies. Do not freeze a host-slice trait as the universal GPU
interface. Quantized, f32, and GPU implementations may have different numerical
contracts; advertise supported capabilities before execution.

For two GPUs, assign contiguous layers first, retain each layer's KV on its owning
device, and transfer hidden activations at boundaries. Commit the logical position
only after all devices complete successfully; a device error invalidates the
session until reset/recreation. Tensor parallelism later requires compatible
head/MLP partitions and matching collectives on every participant.

Future serving introduces a queue in front of execution, memory admission based
on weight plus per-request KV/scratch requirements, cancellation at safe step
boundaries, and bounded output channels. Continuous batching and paged caches
change the cache contract and deserve new ADRs; they are not hidden inside the
initial single-sequence cache.
