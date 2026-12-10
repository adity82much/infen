# Scope and decisions

## Current starting point

The team already has useful foundations: Java, basic system design, threads and
synchronization, stack versus heap, some pointers/references, and undergraduate
linear algebra/calculus. The important gaps are Rust ownership, array memory
layout, floating-point computation, neural-network inference, CPU profiling and
SIMD, GPU architecture, and model formats.

This is a good starting profile. It does not justify beginning with CUDA or a 7B
model. Most early bugs will be shape, layout, indexing, masking, tokenization, or
numerical bugs; a small CPU model makes them observable.

## Product goal

Build an educational inference-only engine that can eventually become fast.
Training, automatic differentiation, optimizers, and datasets are out of scope.
The engine should first explain itself through clear code and tests, then earn
optimization through measurement.

### Included, in order

1. Qwen3-0.6B CPU inference in scalar f32.
2. Correct prefill, KV cache, decoding, and sampling.
3. CPU multithreading and x86 SIMD.
4. Weight-only quantization and memory-mapped loading.
5. NVIDIA single-GPU execution.
6. Two same-vendor GPUs in one host.
7. Optional AMD/Vulkan or HIP backend and serving features.

### Explicitly excluded at first

- training or fine-tuning;
- gradients/autograd;
- a general-purpose tensor library;
- HTTP/OpenAI-compatible APIs;
- continuous batching, speculative decoding, or PagedAttention;
- MoE and multimodal models;
- arbitrary model compatibility;
- Windows/macOS support;
- heterogeneous NVIDIA+AMD tensor parallelism.

## Why Qwen3-0.6B

It is small enough for 16 GB of system RAM in BF16 or expanded f32, but modern
enough to teach the components used in larger decoder-only LLMs: RMSNorm, RoPE,
SwiGLU, grouped-query attention, tied embeddings, causal masking, and KV caching.
Its official checkpoint is safetensors and Apache-2.0 licensed. The model's
[official implementation](https://github.com/huggingface/transformers/blob/main/src/transformers/models/qwen3/modular_qwen3.py)
is available as a semantic reference.

A 7B BF16 checkpoint needs roughly 14 GB for weights alone, before KV cache,
activations, temporary buffers, mappings, the OS, and reference processes. It is
therefore the wrong correctness target on a 16 GB machine. A 7B model becomes a
later quantized acceptance test.

## Terminology correction: an LLM is not a finite-state machine

Autoregressive generation can be described as a state transition:

```text
(token history, KV cache, sampler state) -> next-token distribution -> new state
```

That does not make it a finite-state machine in the usual formal sense. The KV
cache contains a large collection of finite-precision vectors and grows with the
context. Thinking in terms of state transitions is useful for API design, but an
FSM is the wrong mathematical model.

## Complexity model to learn

Let `P` be prompt length, `G` generated-token count, `L` layer count, and `d` the
hidden width.

- Prompt prefill performs all prompt positions together. Dense causal attention
  has a quadratic sequence term, while projections and the MLP scale roughly
  linearly in token count and quadratically in width.
- With a KV cache, one decode step computes Q/K/V only for the new token and
  attends to `P + generated_so_far` cached positions.
- Across `G` decode steps, the attention portion grows like `O(GP + G^2)`.
- The large weight matrices are still read for every generated token. At batch
  size 1, decode is commonly limited by memory bandwidth rather than peak FLOPS.
- Recomputing the entire prefix at every step without a cache is substantially
  more expensive and is not the baseline design.

Always separate **prefill throughput** (tokens/s over a prompt) from **decode
latency/throughput** (ms/token or tokens/s generated). They exercise different
matrix shapes and bottlenecks.

## Architectural principles

1. Correctness oracle before optimization.
2. Safe Rust by default; every `unsafe` block gets a written safety invariant.
3. Backend-independent model orchestration, backend-owned storage and kernels.
4. Shapes and layouts are explicit; hidden transposes are forbidden.
5. No allocation in the steady-state one-token decode loop.
6. Deterministic greedy mode is always available for debugging.
7. Benchmark inputs, build flags, thread counts, hardware, and model hashes are
   recorded with results.
8. Add abstraction only after two real implementations need it.

## Success definitions

### Correct baseline

- Token IDs match the official tokenizer on a Unicode-heavy test corpus.
- Loaded tensor names, shapes, dtypes, offsets, and selected values match Python.
- Every primitive matches NumPy/PyTorch within a declared tolerance.
- Layer checkpoints and final logits match Hugging Face closely enough that
  greedy token IDs agree over a fixed prompt suite.
- KV-cached decode logits match full-prefix recomputation.

### Credible CPU engine

- Release builds run on both the Ryzen 5 7500F and Ryzen 9 6900HS.
- Runtime CPU feature dispatch selects scalar/AVX2/optional AVX-512 kernels.
- Results remain within tolerance across each kernel path.
- Benchmarks separately report load time, tokenization, prefill, first-token
  latency, decode, peak RSS, and context length.

### Credible performance work

An optimization is accepted only if a profiler identifies the target, a
microbenchmark improves, end-to-end performance improves on at least one named
workload, and correctness tests still pass.
