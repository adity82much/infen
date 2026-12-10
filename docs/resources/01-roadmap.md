# Learning and implementation roadmap

The phases are sequential at their correctness gates, but the three team members
can work in parallel within a phase. Estimates assume 45–60 total team-hours per
week. Use them for planning, not as deadlines.

## Phase 0 — Establish the reference environment (2–3 days)

Learn:

- what Ollama, llama.cpp, Hugging Face Transformers, and vLLM each do;
- model repository contents: config, tokenizer files, weights, generation config;
- prompt tokens, logits, probabilities, and sampled token IDs.

Do:

1. Run Qwen3-0.6B through Hugging Face on CPU in Python.
2. Print prompt text, token IDs, tensor shapes, top-10 logits, and generated IDs.
3. Run a llama.cpp GGUF build as a user, not as implementation code.
4. Record resident memory, time to first token, and decode tokens/s.

Exit gate: every teammate can narrate the data flow from UTF-8 input to decoded
output and can distinguish model weights, activations, KV cache, and logits.

## Phase 1 — Rust for systems/numerical code (2 weeks)

Learn only what the engine needs now:

- ownership, borrowing, slices, lifetimes at struct boundaries;
- `Vec<T>`, boxed slices, iterators, enums, traits, generics, and pattern matching;
- `Result`, typed errors, modules, integration tests, and Cargo workspaces;
- `Send`/`Sync`, but not async Rust;
- representation, alignment, `#[repr(C)]`, and the contract of `unsafe`.

Exercises:

1. Parse a small little-endian binary format from `&[u8]` without copying.
2. Create a checked 2D row-major view over `&[f32]` with shape and strides.
3. Implement scalar dot product, matrix-vector multiply, and matrix multiply.
4. Write property tests for indexing and shape rejection.
5. Benchmark row-major versus column-striding traversal.

Exit gate: the team can explain why a returned slice is valid, why two mutable
views cannot alias, and what additional proof an `unsafe` load would require.

## Phase 2 — Numerical computing and inference math (2 weeks)

Learn:

- shapes, axes, strides, contiguous layout, reshape versus transpose;
- broadcasting as an indexing rule, not magical copying;
- f32, BF16, F16, integer quantization, rounding, overflow, NaN/Inf;
- stable reductions and stable softmax using `x - max(x)`;
- embedding lookup, affine projection, RMSNorm, SiLU/SwiGLU;
- scaled dot-product attention and causal masks;
- RoPE and grouped-query attention.

Exercises in NumPy first, then scalar Rust:

1. Stable softmax on `[1000, 1001, 1002]`; show why naive exponentiation fails.
2. RMSNorm on hand-computable vectors.
3. One attention head over four tokens, including a causal mask.
4. GQA head mapping for 16 Q heads and 8 KV heads.
5. RoPE at positions 0, 1, and 10.
6. A SwiGLU block with tiny fixed matrices.

Exit gate: every operation has a written shape equation and Rust results match
NumPy on fixed and randomized cases.

## Phase 3 — Understand exactly one model (1–2 weeks)

Study [Qwen3 anatomy](./03-qwen3-anatomy.md), the official config, weight names,
and Hugging Face implementation. Do not generalize to Llama/Mistral yet.

Build a Python reference script that exports fixtures for:

- tokenizer inputs/outputs;
- one embedding lookup;
- Q/K/V projections before and after QK normalization and RoPE;
- attention probabilities/output for a tiny prompt;
- MLP and one complete decoder layer;
- final normalized hidden state and logits;
- full recomputation versus cached one-token decoding.

Prefer small JSON metadata plus `.npy` or a simple documented raw-binary fixture.
Record library versions, checkpoint revision, prompt, and dtype.

Exit gate: the team can draw a Qwen3 decoder layer from memory and annotate every
edge with its shape for batch size 1.

## Phase 4 — Files and tokens (2–3 weeks)

Implement:

- strict `config.json` parsing and validation;
- safetensors header/offset/dtype parsing over an mmap;
- byte-level BPE using `vocab.json` and `merges.txt`;
- special tokens and a minimal Qwen chat-template formatter;
- model tensor-name validation with actionable errors.

Security/correctness checks:

- checked integer arithmetic for byte sizes and offsets;
- reject overlapping, out-of-range, mis-sized, or unsupported tensors;
- never trust tensor names or shapes just because the file extension is correct;
- test empty strings, arbitrary UTF-8, emoji, combining marks, and special-token
  boundaries;
- compare thousands of encode/decode cases against the official tokenizer.

Exit gate: loading performs no bulk tensor copy, and every expected Qwen3 tensor
is found with an exact expected shape.

## Phase 5 — Scalar f32 model, no KV cache (3–5 weeks)

Implement the simplest readable versions of:

- embedding lookup;
- linear/matrix operations;
- RMSNorm;
- Q/K normalization;
- RoPE;
- causal GQA;
- SwiGLU MLP;
- residual connections;
- final normalization and tied output projection.

Convert BF16 values to f32 at use/load time as needed. Use batch size 1 and short
prompts. Recompute the full prefix for each generated token temporarily; this is
slow but minimizes moving parts.

Debug from the first divergent checkpoint, not from generated prose. Compare
max absolute error, max relative error, mean error, and the index/value of the
largest discrepancy.

Exit gate: fixed prompts produce layer checkpoints close to PyTorch and greedy
generation matches for at least 32 successive tokens.

## Phase 6 — Real generation path (2–3 weeks)

Split inference into two explicit operations:

- `prefill(tokens) -> logits + populated KV cache`
- `decode_one(token, position, cache) -> logits + updated cache`

Then add:

- preallocated per-layer K/V storage;
- stable greedy argmax;
- temperature, top-k, top-p, repetition/presence behavior only after greedy;
- seeded RNG and deterministic test mode;
- stop-token handling and incremental detokenization.

Exit gate: cached and uncached logits agree within tolerance at every position;
the steady-state decode path makes no heap allocations; prompts of 1, 2, 127,
512, and 2,048 tokens behave correctly.

This is the first project release: `v0.1-correct-cpu`.

## Phase 7 — Measurement before optimization (1 week)

Create stable benchmarks for:

- dot/GEMV/GEMM at the actual Qwen matrix shapes;
- RMSNorm, RoPE, attention, and quantized dot products later;
- prompt processing at 32, 128, 512, and 2,048 tokens;
- decode at context depths 32, 128, 512, and 2,048;
- 1 and all physical CPU cores;
- load time and peak resident memory.

Use Criterion for kernel experiments, wall-clock harnesses for end-to-end runs,
`perf stat` for cycles/instructions/cache misses, and flamegraphs or `perf record`
for attribution. Save hardware, kernel, compiler, flags, model hash, and thermal
conditions beside results.

Exit gate: the team can explain the top three costs in both prefill and decode
and has a roofline-style estimate of compute versus memory-bandwidth limits.

## Phase 8 — CPU optimization (5–8 weeks)

Optimize in evidence-driven order:

1. Reuse buffers and eliminate copies/transposes.
2. Choose weight layouts for the dominant GEMV/GEMM access patterns.
3. Tile matrices for caches; separate prefill kernels from decode kernels.
4. Parallelize independent output rows/heads with a persistent thread pool.
5. Let LLVM auto-vectorize simple loops and inspect generated assembly.
6. Add runtime-dispatched AVX2/FMA kernels.
7. Add optional AVX-512 kernels for the Ryzen 7500F only when measured useful.
8. Fuse compatible operations only with a clear numerical contract.

The Ryzen 9 6900HS supports AVX2/FMA but not AVX-512, so AVX2 is the required
portable optimized path. Never compile the entire binary only for AVX-512.

Exit gate: scalar, AVX2, and optional AVX-512 paths pass identical fixtures;
scaling versus physical cores is characterized; speedups are supported by both
kernel and end-to-end data.

## Phase 9 — Quantization and 7B feasibility (4–7 weeks)

Start with an easy-to-audit symmetric blockwise Q8 format, then implement one
llama.cpp-compatible GGUF quantization such as Q8_0 or Q4_0. Learn:

- scale/zero-point choices and group size;
- weight-only versus activation quantization;
- packing, alignment, dequantize-on-the-fly dot products;
- accuracy evaluation using logit error and perplexity, not prose anecdotes;
- why smaller weights often accelerate batch-1 decode by reducing bytes read.

Add GGUF only when it is needed for apples-to-apples llama.cpp comparisons. Do
not implement GPTQ/AWQ before a simple block quantizer works end-to-end.

Exit gate: quantized kernels have unpack/dequant property tests; a quantized
model has bounded quality loss; 7B memory use is safely below the 16 GB limit.

This is the likely `v0.2-fast-cpu` release.

## Phase 10 — Single NVIDIA GPU (6–10 weeks)

Use the RTX 2060 first. Learn CUDA independently with vector addition, reduction,
transpose, GEMM tiling, and softmax before touching the engine.

Implementation ladder:

1. Backend/device/storage interfaces with explicit transfers.
2. CUDA runtime integration and correctness-only kernels.
3. cuBLAS baseline for projections/MLP to establish an attainable floor.
4. Custom RMSNorm, RoPE, sampling, and attention kernels.
5. Pinned host memory, asynchronous copies, streams, and event timing.
6. Kernel fusion and IO-aware attention only after profiling.

The RTX 2060's 6 GB VRAM is enough for Qwen3-0.6B, but it is not a useful target
for BF16-native optimization. Maintain explicit dtype capabilities per device.

Exit gate: CPU and CUDA layer fixtures agree; all GPU timing uses device events
and synchronization correctly; transfers are separately reported.

## Phase 11 — Two GPUs (6–10 weeks)

First require two same-vendor GPUs visible to one Linux host. A 0.6B model will
usually become slower on two GPUs because communication and synchronization cost
more than the saved computation. Use it to validate correctness, then evaluate a
larger model or concurrent requests.

Implement in this order:

1. Layer/pipeline split: contiguous layer ranges per device, one activation
   transfer at the boundary. This is simplest and useful for model capacity.
2. Overlap transfers and computation where possible.
3. Tensor parallelism for linear layers, with explicit all-reduce/all-gather.
4. Compare PCIe transfer time against kernel time before retaining a split.
5. Replicated data parallel execution for throughput across independent requests.

Distinguish goals:

- fitting a model: layer/pipeline split;
- single-request latency: tensor parallelism may help only with fast interconnect;
- aggregate throughput: one replica/request stream per GPU is often simplest.

Exit gate: single- and two-GPU logits agree; communication volume per layer is
derived and measured; speedup or capacity improvement is demonstrated for a
named workload rather than assumed.

## Phase 12 — Serving systems, optional

Only now study continuous batching, paged KV caches, prefix caching, speculative
decoding, request scheduling, backpressure, and an HTTP API. These are the areas
where vLLM is an appropriate conceptual and performance comparison. They are not
needed to learn single-request inference.
