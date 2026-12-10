# Native Radeon RX 6700S inference plan

## Current implementation (2026-10-03)

See [optimization results](optimization-results.md) for validation and commands.
The older status sections below are historical. Prefill is now layerwise in tiles
of up to eight tokens, not token-by-token. Ordinary final-tile heads normalize and
project only the last row; diagnostic logits do not run argmax, while speculative
verification retains every row. Intermediate chunks remain cache-only.

Each session retains bind groups and aligned parameter pages, uploads parameters
once per used page rather than once per operator, and assigns distinct offsets
across **all** tiles in a submission. Pages are never recycled before successful
completion; a failed wait quarantines them until a later successful wait. Position
changes do not grow the arena. Readbacks are persistent; status and output share
one mapping/completion poll. Greedy transfers 4-byte status plus 4-byte token
(8-byte payload, token stored at aligned offset 8); verification copies all tokens.

GPU RoPE computes `head_dim / 2` factor pairs per token once per tile, sharing
them across Q/K, all heads and all layers. Angles retain division by the power,
not reciprocal multiplication. KV has one binding per layer: Qwen3-0.6B at context
4096 requires 32 MiB per binding instead of 896 MiB in one binding. Total KV VRAM
is unchanged. All intermediate nonfinite checks and logical cache transactions
remain in place. The generic weight/output binding is still writable because
argmax writes it; read-only specialization and packed-word decode are future work.

These are implemented arithmetic/allocation/transfer reductions, **not measured
RX 6700S speedups**. Software Vulkan validation cannot substitute for laptop
hardware parity, stable thermal measurements, or full-checkpoint oracle results.

## Additional optimization (2026-09-22)

GPT-5.6 Sol at medium reasoning replaced serial projection dots with 64-lane
workgroup reductions. The vocabulary head uses a two-dimensional dispatch so
large vocabularies remain within per-axis workgroup limits. The WGSL code uses
[workgroup memory and barriers](https://www.w3.org/TR/WGSL/), without requiring
subgroups or FP16 support.

Attention now computes each QK dot once per query head and visible position,
stores its scaled score in session-local scratch, then reuses scores across
output dimensions. This removes the old two QK evaluations per output dimension
(256 dots at head dimension 128). Stable softmax still scans scores per output
dimension. Scratch adds `query_heads * context_capacity * 4` bytes, or 256 KiB
at 16 heads/context 4096, reused across layers and forwards. It adds one dispatch
per layer. The FP32 reduction order changes; numerical parity requires tolerance.

Validation passed all regular targets with all features and four explicitly
selected software Vulkan tests run serially. The new differential case covers
70-wide attention heads, 12 positions, 137 vocabulary rows, multiple embedding
shards, and a 67-row shard that exercises the two-dimensional dispatch tail.
Existing full/split prefill, reset, independent sessions, and failed-forward
rollback/retry checks also passed.

The benchmark now accepts `vulkan` plus an adapter index and prints the exact
adapter identity. Software adapters are rejected by this hardware benchmark.
This host has no `/dev/dri`; RX 6700S throughput and full-checkpoint GPU parity
remain unverified. Prefill is still token-by-token, and dispatch metadata and
bind groups are still transient. These changes reduce redundant computation;
they do not establish a measured Radeon speedup.

## Implementation status (2026-09-20)

The optional `vulkan` feature uses wgpu 26.0.1, the API version resolved and
validated for this implementation. It now implements the complete FP32 Qwen3
decode graph: embedding gather, RMSNorm and per-head Q/K norm, split-half RoPE,
KV write, causal GQA with stable softmax, projections, residuals, SwiGLU, final
norm, and row-sharded tied-output logits. Weights, activations, and KV remain on
the selected Vulkan device; only token IDs, final logits, and numerical status
cross the host boundary for a forward call. Host f32 weights are released after
successful upload. Prefill is deliberately token by token for this first
correctness milestone.

Adapter selection is Vulkan-only, prefers discrete AMD, reports exact identity,
and rejects CPU/unknown software unless explicitly opted in. Size/index/dispatch
arithmetic and the required eight storage bindings are checked. Validation and
OOM scopes become structured engine errors. Candidate KV positions remain
invisible until the whole forward succeeds, and a shader atomic status records
nonfinite norms, attention, activations, and logits.

Lavapipe validation passed a two-layer mixed-sign tiny Qwen with head dimension
4, query width 8 versus hidden width 4, GQA, forced three-row embedding shards,
full versus split prefill, nonzero positions, reset, scalar logit comparison,
independent sessions, context exhaustion, and injected prefill/decode failures
with rollback and retry. The three opt-in Vulkan tests must run serially on this
host because their parallel run crashed the test process; the responsible layer
was not isolated.

The implementation still creates dispatch metadata buffers, bind groups, and
readbacks per forward. GPU weights, activations, pipelines, and KV are
persistent. Batched prefill, fused kernels, persistent dispatch metadata, and
packed weights remain performance stages. This host has no `/dev/dri`, so no
RX 6700S parity or speed claim is made until the hardware commands below run on
that laptop. Full-checkpoint Vulkan logits have also not been compared with the
independent oracle; current Vulkan evidence is the forced-shard tiny-model and
session lifecycle suite described above.

Investigation: 2026-09-20. This document records the pre-implementation plan.

## Decision and evidence

Implement an optional native Vulkan compute backend using safe Rust `wgpu` and
WGSL shaders. This runs this engine's Qwen3 operations on the GPU; it does not
invoke a browser, Python, llama.cpp, or a CPU inference subprocess. Keep the
existing CPU backend as the default and permanent correctness reference.

Mesa's [RADV documentation](https://docs.mesa3d.org/drivers/radv.html) says its
Linux Vulkan driver supports kernel-supported GCN and RDNA graphics GPUs and
compiles SPIR-V into native GPU instructions. This makes Vulkan the practical
RX 6700S route. The [current AMD compatibility matrix](https://rocm.docs.amd.com/en/latest/compatibility/compatibility-matrix.html)
served during investigation identifies itself as ROCm 10.0.0 and lists RX 7000,
RX 9000, and selected professional RDNA2 products, but not RX 6700S. The older
[Radeon ROCm 7.2.1 matrix](https://rocm.docs.amd.com/projects/radeon-ryzen/en/latest/docs/compatibility/compatibilityrad/native_linux/native_linux_compatibility.html)
also omits it. Do not assume professional gfx1030 support means this mobile GPU
is supported, or require an architecture override as the default implementation.

[wgpu 30.0.1 documentation](https://docs.rs/wgpu/30.0.1/wgpu/) describes a safe
native Rust API supporting Vulkan and WGSL, with MSRV 1.87; this workspace uses
Rust 1.93.1 and forbids local unsafe code. Prefer optional `wgpu` with default
features disabled and Vulkan, WGSL, std, and parking_lot enabled, plus optional
`pollster` for synchronous initialization. Confirm exact feature/API names with
the resolved source. Safe byte conversion may use `to_le_bytes`/`from_le_bytes`
initially or a safe casting crate; do not weaken the unsafe-code lint for FFI.

The current host is an Intel i7-7700 system, PCI graphics Intel HD630, with no
`/dev/dri`. It has Vulkan loader/RADV/lavapipe shared libraries but no
`vulkaninfo`, `hipcc`, or `rocminfo`. No RX 6700S measurements or hardware parity
can be claimed here. Dependencies are not cached. A sandbox crates.io request
failed DNS; an automatically approved escalated HTTPS request returned HTTP 200.
The implementation can fetch dependencies with network escalation.

## First complete runnable milestone

Implement full FP32 Qwen3 inference with persistent GPU weights, activations,
and KV cache. Initial prefill may process its chunk token-by-token using the
same GPU decode graph: this is semantically complete native inference, though
prefill performance remains an explicitly documented optimization stage.
Tokenization, generation policy, and sampling stay on CPU. Return only the
final logits and numerical status to host after a forward operation. Projection
offload with CPU norms/attention is a possible intermediate bring-up step, but
is not the completed device-resident milestone and incurs hundreds of round
trips per token.

Suggested files and changes:

1. `Cargo.toml`, `Cargo.lock`: optional `vulkan` feature and dependencies; default
   CPU build remains lean. `src/lib.rs`, `src/engine.rs`, `src/bin/infen.rs`: add
   explicit backend selection and adapter identity reporting; add an adapter
   listing option. A missing feature, GPU, or capability must return a useful
   error before checkpoint materialization where possible.
2. `src/backend/mod.rs`, `src/backend/vulkan/{mod,device,weights}.rs`: own the
   device/queue/pipelines and immutable GPU tensors. Instantiate only Vulkan.
   Enumerate adapters; honor exact index/name selection and prefer a discrete
   AMD GPU for the Radeon option. Reject CPU/unknown software adapters in the
   production GPU path. `force_fallback_adapter: false` alone is insufficient:
   inspect returned adapter type. Never select a laptop's iGPU silently when
   the user explicitly selects RX 6700S. Report name, vendor/device, driver,
   backend, and relevant limits. Fail explicitly on missing hardware.
3. `src/session.rs`, `src/backend/vulkan/session.rs`: use a small enum for CPU
   versus Vulkan execution state, or equivalent narrowly scoped facade. Keep
   common generation lifecycle logic. GPU session owns preallocated device KV,
   scratch, parameter buffers and reusable readback. Retain existing public
   pending-token, reset, context-limit, and prefill rollback behavior. Do not
   force GPU storage into host `&[f32]` kernel contracts.
4. `src/backend/vulkan/shaders/*.wgsl`: embedding gather; FP32 reduction GEMV;
   RMSNorm including per-head Q/K norm; split-half RoPE; KV write; causal GQA
   with stable softmax; output projection; residual; SiLU times up; final norm
   and tied embedding logits. Start with clear reduction kernels and explicit
   bounds checks, no FP16/subgroup/cooperative-matrix assumptions. Preserve
   `query_width = heads * head_dim`, which is 2048 for this model despite hidden
   width 1024. The 8 KV heads map to 16 Q heads. RoPE theta is 1,000,000.
5. Add meaningful backend tests and extend checkpoint parity selection. Update
   README and hardware docs with exact commands, capabilities, limitations and
   the distinction between native GPU execution and measured acceleration.

## Memory and correctness constraints

The local checkpoint config is 28 layers, hidden 1024, intermediate 3072,
16 Q heads, 8 KV heads, head dimension 128, vocabulary 151936. FP32 tied embedding
alone is 622329856 bytes (593.5 MiB). The [wgpu limits](https://docs.rs/wgpu/30.0.1/wgpu/struct.Limits.html)
default to 128 MiB per storage binding and 256 MiB per buffer, so blindly using
defaults cannot load this model. Request supported larger limits or implement
row-sharded embedding/output projection, with aligned shard offsets and correct
global token indices. Do not allocate one multi-gigabyte all-weights binding.
Check limits and checked arithmetic before allocation. Dispatching one workgroup
per vocabulary row exceeds the common 65535 X-dimension limit: tile rows or use
a 2D dispatch. All shaders must handle odd sizes and partial workgroups.

FP32 KV needs `2 * 28 * capacity * 8 * 128 * 4` bytes: 896 MiB at 4096 tokens.
At 40960 positions it is 8.75 GiB before weights, so the model's maximum context
does not fit the target's documented 8 GB VRAM. Session capacity must be explicit
and allocation failure clear. Start acceptance at 512/2048/4096 positions.
Free host materialized weights after successful upload for a GPU engine when
possible. Do not hold duplicate packed full models unnecessarily.

Advance committed KV length only after the whole operation succeeds and outputs
are validated. Writes to candidate positions need not be erased on rollback if
they remain invisible and are overwritten on retry. Preserve pending generated
token on failed decode. Track numerical failures in a device status buffer;
checking only final logits can miss nonfinite intermediates or attention paths.
Handle validation, mapping, device-loss and OOM errors as structured errors.
Reused parameter buffers must not be overwritten before earlier queued dispatches
read them; use distinct aligned parameter regions/dynamic offsets or equivalent
per-dispatch immutable metadata. Multiple sessions require independent scratch
and ordering that cannot interleave mutable resources incorrectly.

## Validation and follow-on performance stages

Run CPU tests with and without the optional feature, compile all shaders, and
validate limit math/selection/errors without hardware. An explicitly test-only
software Vulkan adapter opt-in can exercise tiny-model shader parity here, but
must be identified as software execution and never accepted as Radeon timing.
Explicit hardware tests should fail on unavailable hardware rather than report
a skipped dispatch as GPU correctness success.

On RX 6700S, record `lspci -nnk`, `vulkaninfo --summary`, Mesa/kernel versions,
power mode, temperatures, and selected adapter. Compare each primitive against
scalar with documented FP32 tolerance (initial candidate atol 1e-4/rtol 1e-4,
adjust only using measured error evidence). Compare layer outputs/logits and
greedy token IDs against scalar and the existing reference fixtures, including
nonzero positions, chunked prefill, reset, full-prefix versus cached decode,
context exhaustion and injected failed-forward rollback. Report maximum and RMS
error rather than relying only on text output.

After functional correctness, implement batched/tiled prefill GEMM and attention;
fuse RMSNorm/QKV where useful, residual/norm, and gate/up/SiLU; keep commands in
one submission per forward instead of synchronizing every operator. Reuse bind
groups and buffers. Then evaluate packed BF16/FP16 weights with FP32 accumulation
and later Q8/Q4 weight-only formats. Query exact support before enabling FP16 or
subgroups. No cooperative matrix requirement should gate RDNA2 support.

Benchmark warmed prefill at 1/32/128/512 prompt tokens and decode at
128/512/2048/4096 context using fixed checkpoint/prompts and 32-128 decode steps.
Separate load, upload, shader compilation, prefill, first-token, steady decode,
host-device bytes, peak memory and optional GPU timestamp timings. Run separately
from CPU baselines. RX 6700S speedup remains unverified until these execute on
the actual laptop; this host can deliver code and software-driver correctness
evidence, not the final hardware performance acceptance.
