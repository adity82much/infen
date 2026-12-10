# Infen learning roadmap

This directory is the learning and implementation plan for building a Rust LLM
inference engine from first principles. It is tailored for a team of three with
Java experience, little Rust experience, refreshed undergraduate mathematics,
and no prior numerical-computing or GPU-programming experience.

The first complete target is **Qwen3-0.6B on a single x86-64 CPU**. The first
version prioritizes correctness and comprehension. SIMD, quantization, CUDA,
and multiple GPUs come only after a reference-correct baseline exists.

For the implementation blueprint, read the
[engineering design handbook](../design/README.md): system architecture, proposed
project files, Rust ownership/modules, SOLID, API contracts, and verification.

## Read in this order

1. [Scope and decisions](./00-scope-and-decisions.md)
2. [Learning and implementation roadmap](./01-roadmap.md)
3. [Curriculum and resources](./02-curriculum.md)
4. [Qwen3-0.6B anatomy](./03-qwen3-anatomy.md)
5. [Staged repository architecture](./04-repository-architecture.md)
6. [Correctness and benchmarking](./05-correctness-and-benchmarking.md)
7. [Hardware and future backends](./06-hardware-and-backends.md)
8. [Three-person workflow](./07-team-workflow.md)

## The shortest useful summary

The critical path is:

```text
Rust fundamentals
  -> arrays, shapes, dtypes, and stable floating-point math
  -> decoder-only Transformer math
  -> Python reference oracle
  -> tokenizer + safetensors loader
  -> scalar f32 Qwen3 forward pass
  -> prefill + KV-cached decode + sampling
  -> profile
  -> threads and cache-aware kernels
  -> AVX2/AVX-512 dispatch
  -> quantization
  -> one GPU
  -> two same-vendor GPUs
```

Do not optimize an operation until a small deterministic test compares it to a
NumPy or PyTorch reference. Do not measure end-to-end text alone: token strings
can match while logits are already drifting, or differ after a tiny harmless
floating-point change.

## Definition of “from scratch” for this project

The project implements its own model execution and the model-specific numerical
primitives it needs. It is not intended to become a general tensor framework.

Implement in the project:

- tensor metadata/views needed by Qwen3: shape, strides, dtype, checked indexing;
- scalar reference kernels and later optimized kernels;
- safetensors parsing and model-name-to-weight mapping;
- Qwen byte-level BPE encode/decode and chat-template handling;
- RMSNorm, RoPE, grouped-query causal attention, SwiGLU MLP, residuals;
- prefill, KV-cached decoding, logits, sampling, and generation loop;
- CPU scheduling, SIMD kernels, quantized formats, and later GPU backends.

Use focused infrastructure crates where they do not hide inference concepts:

- `serde`/`serde_json` for configuration and JSON headers;
- `memmap2` for mapped files;
- `half` for BF16/F16 conversions;
- `thiserror` or `anyhow` at appropriate library/CLI boundaries;
- `clap` for the CLI;
- `rayon` only after single-thread correctness;
- `criterion` for microbenchmarks.

Avoid `ndarray`, BLAS, Candle, Burn, tch/PyTorch bindings, or another inference
runtime in the engine path. PyTorch and NumPy are allowed in `tools/reference/`
as an independent correctness oracle.

## First model and initial operating envelope

Use the instruction-tuned `Qwen/Qwen3-0.6B` checkpoint so success is visible as
text generation. It is a dense 28-layer decoder model with 16 query heads, 8 KV
heads, a 1,024-wide hidden state, and a BF16 safetensors checkpoint of roughly
1.5 GB. These are current values from the model's
[official model card](https://huggingface.co/Qwen/Qwen3-0.6B) and
[configuration](https://huggingface.co/Qwen/Qwen3-0.6B/raw/main/config.json).

Constrain the first release to:

- batch size 1;
- prompts up to 512 tokens initially, then 2,048;
- greedy decoding first, then temperature/top-k/top-p;
- f32 arithmetic with BF16 weights converted on load;
- Linux x86-64 and AVX2-capable CPUs;
- one in-flight request and no HTTP server.

Those constraints are temporary learning scaffolding, not the final design.

## Expected duration

Assuming each of three people contributes 15–20 focused hours weekly:

- 4–6 weeks: Rust/numerical/Transformer foundation;
- 8–12 weeks: first correct CPU text generation;
- 16–24 weeks: credible threaded and SIMD CPU engine;
- 24–32 weeks: quantized model path and fair llama.cpp comparisons;
- 32–44 weeks: first CUDA backend;
- 44–56 weeks: multi-GPU experiments and serving-oriented work.

Calendar time will vary substantially. Correctness gates, not dates, decide when
to advance.
