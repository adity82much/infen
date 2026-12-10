# Further inference optimization work

## Current status (2026-10-03)

The backlog below is a **historical 2026-09-20 investigation**, not a description
of today's kernels. See [validated optimization results](optimization-results.md)
for the new implementation, measurements, reproduction commands and limitations.

Completed: portable safe CPU lane vectorization and 1–4-token specialization;
bounded exact-order parallel CPU attention; eight-token layerwise Vulkan prefill;
cache-only intermediate prefill; GPU greedy selection; persistent readbacks;
cooperative projection/norm and shared QK/softmax scores; packed weight formats;
session-local paged dispatch parameters and reusable bind groups; one combined
status/output map/poll; explicit last-row/all-row GPU heads; tile-wide prepared
GPU RoPE factors; per-layer GPU KV bindings. Do not reimplement these stages.

Still pending: full-checkpoint independent GPU oracle parity, RX 6700S timings,
packed-word decode tuning, long-context tiled/fused GPU attention, hardware-led
fusion and scheduling tuning, and load/upload profiling. `auto` remains threaded
CPU; neither software-driver validation nor a projection microbenchmark justifies
promoting the experimental CPU numeric path or claiming Radeon acceleration.

The benchmark now supports Vulkan and workload flags, reuses/reset sessions by
default, and provides explicit `--cold-sessions` trials. `--context` is capacity,
not the committed length: actual long-context timings require long prompts.

## Historical backlog

Reviewed against the implementation on 2026-09-20. This was a prioritized
investigation and implementation backlog; it introduces no runtime changes or new
benchmark results. Benefits below are hypotheses unless explicitly identified as
existing measurements.

## Starting point

The persistent CPU pool, explicit worker counts, experimental lane reductions,
experimental token tiling, and CPU intermediate-prefill head skipping already
exist. Do not count implementing them again as future work. `auto` selects the
exact-reduction threaded path because it won the measured workloads.

Existing i7-7700 results were **9.60 versus 5.19 decode tokens/s** in matched short
CLI trials, and **7.94 tokens/s** in a separate warmed seven-step run. The latter
has no matched warmed baseline. On the 42-token workload, threaded prefill took
about **3.11 s**, while the experimental lane/tile path took about **6.17 s**.
These results do not establish the best settings for the Ryzen target machines.
See the [CPU results](design/07-cpu-inference-performance-plan.md).

Vulkan already executes the full FP32 graph with resident weights, activations,
and transactional KV storage. Validation covers software-Vulkan tiny models and
session behavior; full-checkpoint Vulkan oracle parity and actual RX 6700S
performance remain unverified. See the [Radeon status](radeon-inference-plan.md).

## Priority and dependencies

| Priority | Work | Intended benefit | Main gate |
| --- | --- | --- | --- |
| P0 | Reproducible profiling and full GPU parity | Establish trustworthy optimization decisions | Same workload/build; independent reference |
| P1 | CPU scheduling and projection-kernel experiments | Lower decode overhead and improve prompt throughput | Beat current threaded path, not the old baseline |
| P1 | Reuse Vulkan dispatch and readback resources | Reduce host allocation, encoding, and synchronization overhead | No in-flight parameter overwrite or session interference |
| P1 | Share GPU attention scores across output dimensions | Remove redundant score computation | Cached/full-prefix parity at long contexts |
| P1 | Cooperative GPU projection and normalization kernels | Improve access patterns and parallel reduction | Tail/barrier correctness and hardware measurements |
| P1 | Skip unconsumed GPU prefill heads | Avoid repeated vocabulary scans and readbacks | Public prefill rollback remains atomic |
| P2 | Batched GPU prefill | Reuse weights across prompt tokens | Causal masking with a committed prefix |
| P2 | Packed weights, first BF16 then quantization | Reduce weight bandwidth and capacity costs | Conversion cost and quality measured separately |
| P2 | RoPE reuse, CPU attention parallelism, fusion | Reduce repeated arithmetic and intermediate traffic | Preserve numerical and observer contracts |
| P2 | KV sharding and GPU greedy selection | Improve usable context capacity and reduce transfers | Device limits, ties, and error checks |
| P3 | Loading and multi-session scheduling | Improve startup and aggregate throughput | Separate startup/throughput from single-session latency |

P0 is a prerequisite for promoting changed numeric kernels. CPU work can proceed
independently of GPU hardware availability. GPU development can use explicit
software validation, but Radeon acceleration claims require the target device.

## P0: Improve measurement and establish GPU correctness

The [benchmark harness](../src/bin/infen_bench.rs) currently benchmarks CPU only,
warms once, requests eight output tokens, and chooses context/chunk sizes from
prompt length. Extend it with explicit backend, adapter, context, chunk size,
warmups, and decode length. Use fixed token IDs for kernel/engine comparisons;
keep tokenizer and stdout timing separate. Count actual committed decode steps,
not the first token sampled from prefill logits.

Measure prompt lengths 1/8/32/128/512 and decode at committed lengths
128/512/2048/4096 where capacity permits. Sweep CPU workers 1/2/4/8 and the
machine's available count. Run at least five warmed trials with 32–128 decode
steps, including per-step latency as context grows. Record compiler flags,
checkpoint revision, adapter/driver, power mode, peak RAM/VRAM, and p50/p95.
Alternate competing CPU implementations rather than comparing unrelated runs.

Instrument projection, attention, RoPE, host command encoding, queue completion,
and readback separately. Add GPU timestamps only when the adapter exposes the
needed capability; report end-to-end wall time too. Retain a timing method that
works when hardware performance counters are unavailable.

Extend [checkpoint_parity](../src/bin/checkpoint_parity.rs), currently a CPU
runner, to observe GPU layer boundaries and final logits. Test the full pinned
checkpoint, embedding shards, cached decoding, nonzero positions, and greedy
tokens against the independent oracle before changing GPU math. Keep the
existing FP32 tolerances unless error analysis justifies a separate contract.
Investigate the observed parallel software-Vulkan test-process crash separately;
serial test success does not establish concurrent-driver reliability.

## P1: CPU projections and scheduling

Evidence: [threaded.rs](../src/kernel/threaded.rs) calls `pool.install` for each
projection and uses `par_iter_mut` over output cells. Rayon splits this work into
tasks; this is not one OS thread or necessarily one task per cell. The default
GEMM recalculates token/output indices for each cell and performs independent
dots. The optional tile exposes only `ceil(tokens / 4)` top-level chunks on its
tiled branch, and its measured regression means it should remain experimental.

Investigate separately:

1. Enter the pool once around a forward/chunk, then execute nested parallel
   kernels inside it; compare scheduling overhead before changing the design.
2. Benchmark contiguous output blocks and minimum split sizes by projection
   shape. Sweep the current fixed `256 * 1024` multiply threshold and bypass
   scheduling where a one-worker or small operation benefits. Rayon's
   [indexed iterator API](https://docs.rs/rayon/1.12.0/rayon/iter/trait.IndexedParallelIterator.html)
   provides split-granularity controls.
3. Prototype token-by-output-by-input tiles with enough output blocks to occupy
   workers. Use safe disjoint output slices and preallocated scratch if layout
   conversion is needed. Include conversion cost in the benchmark; avoid another
   full FP32 weight copy merely to improve a microbenchmark.
4. Inspect release assembly for the lane kernels. Independent accumulators do
   not by themselves prove useful SIMD. Compare generic and local
   `target-cpu=native` builds separately. Preserve `unsafe_code = "forbid"` and
   the scalar reference; a maintained safe kernel abstraction is an option to
   evaluate, not a reason to silently relax that constraint.

Acceptance: shape/tail and cancellation-heavy differential tests, the independent
checkpoint oracle, short/long prompts, and warmed decode. Change `auto` only
after a repeatable win against the **current** threaded implementation.

## P1: Reuse Vulkan command resources

Evidence: [VulkanModel::op](../src/backend/vulkan/qwen.rs) creates a parameter
buffer, an entries vector, a bind group, and a compute pass per operation.
`forward` creates two readback buffers and a new host logits vector. It waits for
submission completion, then maps status and logits separately. There is already
one submission per forward; eliminating per-operator submissions is not pending
work.

The graph has 18 operations per layer. For 28 layers, a decode token records
`506 + embedding_shard_count` operations including embedding and final output.
This is a static code count, not a timing measurement.

Prebuild session-specific bind groups and aligned parameter storage. Separate
constant layer metadata from token/position metadata. Allocate persistent
readback buffers, batch mapping requests or combine status/logit readback where
appropriate, then copy into the session's existing host output allocation.
Explicitly unmap before reusing mapped buffers. Immutable parameter regions or
an in-flight ring must keep earlier dispatches from seeing later positions.

Consider operation-specific layouts with read-only weight bindings instead of
the current generic eight-binding layout and dummy buffers. Fuse passes only
when resource usage and dependency rules permit it. Preserve the device operation
lock: shared error scopes cannot safely be interleaved simply to increase
concurrency. Measure allocations, encoding time, polling/mapping time, and token
latency; some waiting is unavoidable because the next token depends on logits.

## P1: Remove redundant GPU attention work

Evidence: the `attention` entry in [qwen.wgsl](../src/backend/vulkan/qwen.wgsl)
assigns one invocation to each output dimension. Every invocation recomputes
the same Q·K scores for its head, once to find the maximum and again for the
weighted result. With head dimension 128, a head/key score is calculated
**256 times** across those invocations and passes. This does not imply a 256×
end-to-end speedup.

Start with shared score computation: calculate each head/key score once,
normalize across visible positions, then parallelize the value accumulation
over output dimensions. Compare a reusable score buffer against a workgroup
implementation. A later online-softmax/tiled design can avoid storing the full
score matrix; [FlashAttention](https://arxiv.org/abs/2205.14135) is a reference
for reducing attention memory traffic, not a drop-in RDNA2 kernel.

Validate GQA head mapping, absolute positions, prefix-plus-chunk causal masking,
long-context reductions, and nonfinite status propagation. Measure attention
time by context length so score-buffer traffic is not mistaken for a free win.

## P1: Cooperative GPU reductions

`gemv` and `head` assign a whole serial dot product to one invocation. Adjacent
invocations access different rows with a column-width stride. `norm` similarly
assigns an entire row to one invocation, so hidden-state normalization has only
one useful invocation despite a 64-invocation workgroup.

Prototype workgroups that cooperate across input columns, reduce partial sums,
and write one or several output rows. Use workgroup memory first; query device
support before adding subgroup-specific variants. Mask tails without allowing
some invocations to bypass barriers that others execute. The
[WGSL specification](https://www.w3.org/TR/WGSL/) defines workgroup storage,
barriers, and uniformity rules; verify the subset accepted by the pinned wgpu
compiler rather than assuming every newest language feature is available.

Tune workgroup sizes, rows per group, and input tiling on RX 6700S. Preserve
output-shard offsets and dispatch limits. Reduction order changes require
primitive, layer, and full-checkpoint parity; test near-tied greedy outputs.

## P1–P2: Eliminate unused GPU heads, then batch prefill

[Session::prefill](../src/session.rs) requests cache-only intermediate chunks on
CPU, but calls the regular GPU `forward` for every chunk. GPU `forward` already
skips heads for all but the last token **within each chunk**. It still calculates
and reads back a vocabulary vector at the end of each intermediate chunk.

Add a GPU cache-only forward mode for those intermediate chunks. Skip final norm,
head, and logits readback, while retaining numerical status validation and public
prefill rollback. One avoided head skips scanning 622,329,856 FP32 embedding
bytes for this checkpoint, plus its output transfer. Test one chunk, exact chunk
multiples, partial final chunks, and failure in a later chunk.

Then replace token-at-a-time GPU prefill with layer-wise batched projections and
causal attention tiles. Allocate explicit chunk-shaped scratch, append candidate
KV, and compute only the final consumed output head. Preserve query width 2048
versus hidden width 1024. Treat prefill GEMM and decode GEMV as separate kernels;
benchmark time to first token and peak scratch memory, not just decode speed.

## P2: Reduce weight traffic

[Engine loading](../src/engine.rs) expands checkpoint weights to FP32. Evaluate
retaining BF16 storage with FP32 accumulation on CPU and GPU before adding more
lossy formats. BF16 uses half the FP32 storage bytes, but conversion/unpacking
may erase the bandwidth benefit. BF16 and FP16 are different formats; casting
BF16 weights to FP16 is not an exact storage-only optimization. GPU packed-u32
BF16 decoding is a candidate that does not assume native BF16 arithmetic.

If bandwidth measurements support it, add a separately selected Q8 format, then
consider Q4 with per-block scales and explicit layout/version metadata. Evaluate
embedding/output-head sensitivity, load/packing time, memory, and representative
sequence quality. Quantized paths need a documented error/quality budget, not
arbitrary widening of FP32 oracle tolerances. Keep FP32 as the reference.

## P2: Smaller arithmetic and memory improvements

| Opportunity | Evidence and proposed change | Validation |
| --- | --- | --- |
| Prepare RoPE factors | CPU `apply_rope` and GPU `rope` repeat powers/trigonometry across heads and layers. Prepare per-position factors in reusable scratch and share them across Q/K and layers. | Preserve the current exponent/division convention; test long and nonzero positions. |
| Parallel CPU attention | Scalar `causal_gqa` loops serially over query tokens/heads with one score workspace. Partition independent outputs and provide bounded per-worker score scratch. | Avoid scratch races; benchmark longer contexts and cap added memory. |
| Normalize only the consumed CPU output row | Normal forwards normalize all final hidden rows, then use only the last for logits. Normalize the last row in the unobserved path. | Preserve all-row `FinalNorm` observer output and existing finite-value guarantees. |
| Fuse selected operations | Residual, norm, Q/K norm/RoPE, and gate/up/SwiGLU have separate loops or GPU dispatches. Start with pairs whose data dependencies permit fusion. | Count eliminated reads/writes and dispatches; retain numerical checks and inspect register pressure. |
| Shard GPU KV by layer | Current KV is one storage binding. Its size is `2 * 28 * capacity * 8 * 128 * 4` bytes: 448 MiB at 2048 positions, 896 MiB at 4096. Per-layer buffers reduce the binding-limit requirement. | Sharding does not reduce total VRAM; check adapter limits, bounds, reset, rollback, and maximum usable context. |
| GPU greedy reduction | Each GPU forward returns 151936 FP32 logits, or 607744 bytes, for CPU sampling. Return an argmax/status result in an explicit greedy fast path. | Preserve lowest-token-ID tie breaking, all-logit finiteness checks, stop/pending-token semantics, and a full-logit diagnostic path. |

## P3: Startup and multiple sessions

Checkpoint loading holds file bytes while creating FP32 weights; Vulkan upload
also constructs byte vectors. Investigate bounded tensor reads, direct conversion
into upload staging, and versioned packed-weight caches. Compare cold load, warm
load, upload time, and peak resident memory independently of steady inference.
Preserve safetensors bounds and finite-value validation. Memory mapping is only
an option if its API can fit the repository's safety policy.

For multiple sessions, first measure pool oversubscription from loading several
CPU engines and reuse a loaded engine where appropriate. GPU asynchronous
submission or batching may improve aggregate throughput, but autoregressive
dependencies limit overlap within a single session. Preserve separate scratch/KV
and correct scoped-error ownership; benchmark fairness and per-session latency
before removing serialization. Speculative decoding, multi-GPU execution, and
prefix caching are later workload-driven projects, not prerequisites for fixing
the concrete single-model costs above.

## Suggested implementation order and completion criteria

1. Extend benchmarks and complete full-checkpoint GPU parity on the target device.
2. Independently evaluate CPU scheduling, GPU resource reuse, and GPU cache-only
   prefill chunks; retain only measured wins.
3. Implement shared-score attention and cooperative GPU reductions, one kernel
   family at a time, with independent parity at each step.
4. Add batched prefill and profile again before deciding between packed weights,
   attention improvements, and fusion.
5. Address KV capacity, greedy readback, startup, and concurrency according to the
   measured workload.

For each change, record the exact workload/build, before/after timings and memory,
maximum numerical error, and unchanged or changed generation behavior. Exercise
shape tails, reset, cache boundaries, failed-forward rollback/retry, and independent
sessions. Keep software Vulkan tests explicit and serial until the crash is
understood. Never report software-driver speed as RX 6700S performance, silently
fall back from GPU to CPU, or promote an experimental path because its name says
`optimized`.
