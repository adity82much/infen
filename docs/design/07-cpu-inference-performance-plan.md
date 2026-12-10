# CPU inference performance investigation and implementation plan

## Current implementation (2026-09-26)

The optimized CPU GEMM partitions work across both four-token tiles and output
row tiles. This keeps workers occupied for small batches and shares loaded
weights across the token positions used by speculative verification. Shape
checks finish before output writes. Awkward tail sizes were compared against
the scalar path with one and three worker threads.

Greedy prompt/history n-gram speculation is an explicit `--speculative-ngram`
option. The verifier processes a candidate chunk through the model once, then
projects vocabulary logits in bounded tiles of at most four positions. It
compares predictions with proposed tokens in order, truncates rejected KV
positions, and queues only verified outputs. KV publication follows a complete
successful forward. Session counters report proposal count, accepted tokens,
and verification rounds; reset clears them. Deterministic tests cover early
and middle rejection, full acceptance, stop tokens, context and generation
limits, no proposal, reset, and failed-forward retry. The CPU library suite
passed 127 tests with one full-checkpoint opt-in test ignored.

The benchmark now measures all calls after the first emitted token as decode
wall time and counts every subsequent output token, including queued
speculative tokens. No matched throughput measurement has established a CPU
speedup for the new scheduling or speculative path. The 2026-09-22 and
2026-09-20 results below describe earlier implementations.

## Additional optimization (2026-09-22)

Threaded and optimized forwards now prepare chunk-local RoPE sine/cosine
factors once and reuse them across Q/K heads and layers. Scalar retains its
independent calculation. For Qwen3-0.6B this reduces factor evaluations from
28 × (16 + 8) = 672 per position/frequency to one. Two reusable scratch arrays
add `chunk_capacity * head_dim * 4` bytes (256 KiB at chunk 512/head dimension
128), with no allocation per forward.

GPT-5.6 Sol at medium reasoning implemented this change. Exact kernel comparison
and model prefill/cached-decode comparison cover the reference behavior.
A diagnostic release comparison used the pinned checkpoint, 26 prompt tokens,
optimized dispatch, four workers, one warmup and three trials. Prefill p50 was
4126.497 ms before and 4341.681 ms after; decode p50 was 6.034 versus 6.205
tokens/s. These mixed short-run results do **not** establish an end-to-end
speedup. The baseline was the pre-existing September 20 release executable,
not rebuilt from a captured source revision or preserved separately; this is
an additional limitation of the comparison. Projection performance remains the
larger CPU opportunity.

The same command was run before and after `cargo build --release --bin infen_bench`:

```sh
target/release/infen_bench \
  checkpoints/Qwen3-0.6B/c1899de289a04d12100db370d81485cdf75e47ca \
  'Explain how a transformer uses attention to process a sequence of tokens, and describe how key value caching changes autoregressive generation.' \
  3 optimized 4
```

## Implementation status (2026-09-20)

Implemented with Rayon 1.12: an engine-owned persistent pool, explicit
`--threads`, exact-reduction `threaded`, and tolerance-validated `optimized`
dispatch. On this i7-7700, persistent exact reduction won the measured real
workloads and is therefore `auto`; the lane-reduced/tiled implementation remains
an explicit experimental choice. Exact threaded GEMM exposes every token/output
cell to the pool. Optimized GEMM uses eight independent f32 lanes, scalar tails,
short-prompt flattened scheduling, and a four-token shared-weight tile for
larger prompts. Neither path adds a packed model-weight copy.

The independent v4 checkpoint oracle passed 7 tensors / 334,592 elements. The
maximum optimized final-logit absolute error was 6.2704e-5 and greedy token
11079 was unchanged. Intermediate prefill chunks now commit KV without final
normalization or the tied vocabulary head; the last chunk preserves
transactional logit/cache publication.

The added `infen_bench` harness loads once, performs one warmup session, emits
per-trial CSV, accepts scalar/threaded/optimized selection, and uses nearest-rank
p50/p95 statistics. Five final 8-thread trials with the original five-token
prompt, context/chunk 64, and eight requested output tokens measured threaded
prefill 366.9/415.8/538.9/434.2/450.7 ms (p50 434.2 ms) and seven cached decode
forwards at 7.94/8.34/7.36/7.87/8.18 tok/s (p50 7.94 tok/s). This warmed
seven-step run did not use the same protocol as the earlier baseline and is
reported independently. In the matched short CLI protocol, three persistent
threaded trials measured prefill 460.6/464.5/377.5 ms and a 9.60 tok/s median
for three decode forwards, versus the thread-spawning baseline medians of
465.8 ms and 5.19 tok/s. That short diagnostic is about 85% faster in decode;
the longer warmed result is the more conservative throughput figure.

A 42-token workload exercises longer-prompt scheduling: three threaded trials
measured 3.112/3.154/3.104 s prefill (p50 3.112 s) and 7.21/7.45/7.68 tok/s
decode. The optional lane/tile path measured about 6.17 s prefill and 6.56
tok/s median on the same workload, which is why it is not selected by `auto`.

Investigated 2026-09-20 by the requested GPT-6 Astra medium investigator. This document proposes work for the GPT-5.6 Sol medium implementer; investigation changed no runtime code.

## Evidence and baseline

The host is an Intel Core i7-7700 (4 physical cores, 8 logical CPUs), x86-64 with AVX2/FMA and 8 MiB L3. Compiler: rustc 1.93.1; Linux 7.0.0-31-generic. Default Cargo release profile, no target-cpu override. Full pinned Qwen3-0.6B checkpoint is available at `checkpoints/Qwen3-0.6B/c1899de289a04d12100db370d81485cdf75e47ca`. No Git revision can be obtained because workspace Git metadata is unavailable.

Workload: raw prompt `The capital of France is` (5 tokens), context 64, greedy, 4 emitted tokens (3 actual cached decode forwards). Three process trials per backend; first scalar trial includes freshly built executable, build excluded from CLI timings. Subsequent trials alternate threaded/scalar. All outputs are exactly ` Paris. The capital`.

| Backend | Prefill, seconds | Three decode forwards, seconds | Median decode tokens/s |
| --- | --- | --- | --- |
| Scalar | 2.448, 2.447, 2.452 | 1.879, 1.876, 1.875 | 1.60 |
| Threaded | 0.451778, 0.465837, 0.511155 | 0.579838, 0.521220, 0.578060 | 5.19 |

Load time was 3.065–3.126 seconds; session allocation 8.3–10.3 ms. These are short diagnostic trials, not a statistically strong warmed benchmark. Power state and memory bandwidth were not measured. `perf stat` is unavailable due to perf_event_paranoid=4; no system settings were changed.

Reproduce with:

```sh
cargo build --release --bin infen
target/release/infen generate --model checkpoints/Qwen3-0.6B/c1899de289a04d12100db370d81485cdf75e47ca --prompt 'The capital of France is' --context 64 --max-new-tokens 4 --sampling greedy --cpu threaded --timings
```

### High-confidence bottlenecks

1. `src/kernel/threaded.rs` creates fresh scoped OS threads, thread names, handle vectors, and queries available parallelism for every GEMV/GEMM. Each Qwen forward has 28 layers × 7 projections plus one vocabulary projection = 197 worker groups; with 8 workers this is approximately 1,576 thread starts per generated token. Existing row parallelism already helps, but startup/join overhead remains directly evident in the code.
2. Both projection backends use a strictly ordered scalar f32 accumulator for each output. Release disassembly of `scalar::gemm` confirms a dependency chain of scalar `mulss`/`addss`, with no packed multiply/add in its dot loop. LLVM explains why reassociation is required to fully vectorize most floating-point reductions in [its vectorizer documentation](https://llvm.org/docs/Vectorizers.html). This makes independent lane accumulators a strong candidate without requiring unsafe intrinsics or global fast-math.
3. GEMM computes independent dots for every token/output pair; it has no token tile to reuse a loaded weight across multiple prompt rows. Qwen shapes are Q `[2048,1024]`, K/V `[1024,1024]`, O `[1024,2048]`, gate/up `[3072,1024]`, down `[1024,3072]`; tied vocabulary projection `[151936,1024]`. Prefill should exploit weights shared between prompt tokens.
4. `Session::prefill` computes vocabulary logits after every internal chunk, but only consumes the final chunk logits. One head scan is 155,582,464 f32 weights (622,329,856 bytes). Skipping intermediate heads is exact and particularly useful when prompts exceed chunk capacity.
5. RoPE recomputes powf and sin_cos for every head in every layer. The same position/frequency factors can be prepared once and shared by Q/K heads and layers. This is lower priority than projection work.
6. Weights are expanded from BF16 to f32. All decoder projections plus the head scan about 2.4 GB of f32 weights per decode; memory traffic becomes a limiting factor after compute is accelerated. Packed BF16 or quantization deserves a subsequent measured milestone, not a silent numeric-format change in this implementation.

## Proposed implementation sequence

### 1. Repeatable measurement and safe projection acceleration (required)

Keep `unsafe_code = "forbid"` and retain the readable scalar backend unchanged as oracle. Preserve the existing exact-reduction threaded option if introducing a changed reduction order; add an explicitly documented optimized dispatch or otherwise clearly change the threaded numeric contract and its tests. Do not globally enable fast-math or require AVX2 on every target.

Add optimized safe-Rust dots using several independent f32 accumulator lanes (e.g. 8), explicit fixed-width indexing/chunks, and a scalar remainder. This permits instruction-level parallelism and potential SLP vectorization. Reduction order is intentionally different: validate with relative plus absolute error, independent fixtures, and checkpoint logit/greedy parity. Inspect generated assembly before calling the result SIMD. A later target-cpu=native benchmark is useful, but keep it separate from the portable build comparison.

Replace per-projection thread spawning with a persistent pool. Prefer Rayon through its safe API, built once per engine and borrowed by model/session views; do not build a pool per session or per projection. [Rayon ThreadPool documentation](https://docs.rs/rayon/latest/rayon/struct.ThreadPool.html) describes using `install()` to run nested parallel operations within a chosen pool. Use disjoint mutable output chunks and immutable borrowed weights/inputs. Resolve worker count once, add an explicit CPU thread count option with validation (and CLI `--threads`), cap workers by useful work and rows, and retain a serial small-work threshold. Avoid relying solely on logical CPU count: benchmark 1/2/4/8 threads on this 4C/8T host. Return pool construction errors at engine load. If dependency acquisition is blocked, still implement and measure safe lane accumulation; document the pool as blocked rather than substituting unsafe lifetime tricks.

Files: `Cargo.toml`, `Cargo.lock`, `src/kernel/{mod,threaded}.rs`, new optimized kernel module if needed, `src/engine.rs`, `src/model/qwen3.rs`, `src/bin/infen.rs`, relevant tests/docs. Coordinate these shared files with the GPU work in the same implementer.

### 2. Prefill GEMM reuse (required)

Build a small token-by-output tile, initially 2–4 prompt rows and a small output-row block, sharing each weight load across token accumulators. Keep input/output row-major contracts, validate all shapes before output writes, and handle width/token/output tails. Use direct GEMV for a single input row. Avoid a mandatory second full f32 copy of model weights or heap allocations in projection calls. Benchmark real projection dimensions with prompt lengths 1/8/32/128; select tiles based on end-to-end improvements rather than microbenchmark alone.

### 3. Eliminate unconsumed intermediate prefill logits (required)

Add an internal forward mode for cache-only prompt chunks. `Session::prefill` requests logits only on the last chunk; preserve observed full-forward semantics for parity diagnostics. Skip final normalization and head only when their values are unconsumed. Preserve cache publication guarantees: any failed public prefill resets the whole logical session, and logits are usable only after final success. A failed final head must not publish its cache reservation. Exercise prompts exactly one chunk, exactly two chunks, and odd final chunks, and compare final logits/history/committed length against unchunked execution.

Files: `src/session.rs`, `src/model/qwen3.rs`, tiny session/model tests.

### 4. Prepared rotary factors (secondary if measured useful)

Prepare per-position sin/cos using exactly the existing exponent/division convention once per forward chunk in reusable session scratch, then apply it across every layer and Q/K head. This avoids allocating an entire max-context table per session. Keep scalar RoPE as independent reference; test position offsets, multiple heads, odd invalid dimensions, and long positions. Do not replace division by multiplication by reciprocal without accounting for numerical differences.

## Validation and acceptance

- Run `cargo test --all-targets --locked --offline` after the final dependency set is available. Existing parent baseline: all tests pass.
- Differential projection tests need awkward dimensions around the chosen lane/tile width, non-multiple output rows, single-token and multi-token modes, explicit one/multiple worker cases, cancellation-heavy values, and f64 or independent fixture expectations. Scalar/threaded exact comparisons can stay only where reduction order truly remains identical.
- Test full tiny-model cached decode versus full-prefix, chunked versus unchunked prefill, session independence/reset, capacity and rollback. Do not weaken finite-value checks merely for speed.
- Independent checkpoint oracle files already exist at `/tmp/qwen3-0.6b-reference-v4` (also earlier versions). Current `checkpoint_parity` runner uses Threaded dispatch explicitly; extend its backend selection so the actually optimized path is checked. Run the v4 oracle with the checkpoint and retain its existing boundary tolerances, greedy ID and margin checks. Investigate any failure before considering tolerance changes.
- Add a small repeatable benchmark tool/harness separating model loading, warmup, prefill, and actual decode forwards. Record backend, thread count, prompt/cache lengths, trials and p50/p95. Do not count the first sampled token as a decode forward. Include the CLI workload above for direct baseline comparison and a longer multi-chunk workload for the skipped-head improvement.
- Compare identical release build flags with at least three warmed trials, fixed hardware/thread count, and no concurrent CPU-heavy work. An optimized default should materially exceed the existing threaded median (~5.19 decode tok/s on this diagnostic workload), while preserving independent correctness and avoiding material prefill regression. If one kernel regresses, keep it opt-in or revise its dispatch threshold; report actual data rather than promising a speedup.
- Report memory costs for the pool/tile/scratch changes. Keep BF16 packing, quantization, parallel attention, and residual/norm fusion as follow-up opportunities unless the measured profile makes them necessary.
