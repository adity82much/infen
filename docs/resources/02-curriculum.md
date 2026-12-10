# Curriculum and resources

The list is deliberately ordered and pruned. “Read” means understand the main
idea and take notes; “work” means reproduce examples and write code. Primary and
official sources are preferred. Access dates and exact library versions should
be recorded when fixtures are created because implementations evolve.

## 1. Rust foundation — work now

1. [The Rust Programming Language](https://doc.rust-lang.org/book/): work through
   chapters 1–10, 12, 13, 15, 16, and 18. Spend extra time on chapters 4
   (ownership), 8 (collections), 9 (errors), 10 (traits/lifetimes), and 16
   (concurrency). Skip async initially.
2. [Rustlings](https://github.com/rust-lang/rustlings): do exercises alongside
   the corresponding Book chapters; do not wait to finish every exercise.
3. [Rust by Example](https://doc.rust-lang.org/rust-by-example/): use as a quick
   alternative explanation, not as a second cover-to-cover book.
4. [The Cargo Book](https://doc.rust-lang.org/cargo/): read package layout,
   workspaces, features, profiles, tests, and benchmarks as they become relevant.
5. [The Rustonomicon](https://doc.rust-lang.org/nomicon/): defer until the first
   justified unsafe SIMD or allocation code. Read the relevant chapter in full
   before writing that unsafe code.

Deliverable: the Phase 1 binary parser and matrix-view exercises with unit tests,
`cargo fmt`, and clean `cargo clippy --all-targets --all-features`.

## 2. Python and arrays — work now, narrowly

1. [Python tutorial](https://docs.python.org/3/tutorial/): skim syntax, functions,
   modules, virtual environments, and file I/O. Java experience makes the rest
   unnecessary for this project.
2. [NumPy absolute basics](https://numpy.org/doc/stable/user/absolute_beginners.html)
   followed by the [NumPy quickstart](https://numpy.org/doc/stable/user/quickstart):
   work arrays, shapes, axes, dtypes, indexing, broadcasting, reductions,
   matrix multiplication, views, and copies.
3. [PyTorch beginner tensors and model basics](https://docs.pytorch.org/tutorials/beginner/basics/intro):
   work tensors, model construction, and save/load. Skip datasets, training loops,
   optimization, and autograd details; the project uses PyTorch as an oracle.
4. [`torch.inference_mode`](https://docs.pytorch.org/docs/stable/generated/torch.autograd.grad_mode.inference_mode.html):
   use it in reference scripts so no gradient graph is built.

Deliverable: a Python script that loads Qwen3-0.6B, tokenizes one prompt, executes
in inference mode, and saves selected intermediate arrays plus metadata.

## 3. Math refresh — work, do not merely watch

Review only the math used by a forward pass:

- vectors, dot products, matrix multiplication, transpose, norms;
- exponentials/logarithms, probability distributions, categorical sampling;
- numerical error, floating-point ranges, stable summation and softmax;
- Big-O with two variables, plus the distinction between operations and bytes.

Resources:

1. [MIT 18.06 Linear Algebra lectures](https://ocw.mit.edu/courses/18-06-linear-algebra-spring-2010/):
   use lectures/notes on multiplication, vector spaces, orthogonality, and
   eigenvalues only where rusty.
2. [What Every Computer Scientist Should Know About Floating-Point Arithmetic](https://docs.oracle.com/cd/E19957-01/806-3568/ncg_goldberg.html):
   read rounding/error, cancellation, guard digits, and special values.
3. [IEEE 754 background](https://standards.ieee.org/ieee/754/6210/): know what the
   standard defines; a paid standards document is not required reading.

Required notebook: derive and test stable softmax, RMSNorm, one attention head,
RoPE, and SwiGLU using tiny numbers that can be checked by hand.

## 4. Transformer and Qwen model — work next

Read in this order:

1. [The Illustrated Transformer](https://jalammar.github.io/illustrated-transformer/)
   for an initial visual model. Note that the original encoder-decoder design is
   not exactly Qwen's decoder-only architecture.
2. [Attention Is All You Need](https://arxiv.org/abs/1706.03762), sections 3 and
   5 first. Derive scaled dot-product attention and masking.
3. [The Annotated Transformer](https://nlp.seas.harvard.edu/annotated-transformer/)
   as executable clarification of the original paper; do not copy its architecture.
4. [RMSNorm paper](https://proceedings.neurips.cc/paper/2019/hash/1e8a19426224ca89e83cef47f1e7f53b-Abstract.html).
5. [RoFormer/RoPE paper](https://arxiv.org/abs/2104.09864), concentrating on the
   rotation equations and relative-position property.
6. [Grouped-query attention paper](https://arxiv.org/abs/2305.13245), especially
   the relationship among MHA, MQA, and GQA.
7. [Qwen3 technical report](https://arxiv.org/abs/2505.09388), then the
   [Qwen3-0.6B model card](https://huggingface.co/Qwen/Qwen3-0.6B),
   [exact config](https://huggingface.co/Qwen/Qwen3-0.6B/raw/main/config.json), and
   [official Transformers implementation](https://github.com/huggingface/transformers/blob/main/src/transformers/models/qwen3/modular_qwen3.py).

Read implementation source from the public forward method inward. Treat it as
the model contract, then verify behavior through fixtures rather than transcribing
code blindly.

## 5. Tokenizer and checkpoint formats — work with Phase 4

1. [Hugging Face BPE chapter](https://huggingface.co/docs/course/en/chapter6/5):
   understand merge ranks and byte-level BPE.
2. Qwen3's [tokenizer configuration](https://huggingface.co/Qwen/Qwen3-0.6B/raw/main/tokenizer_config.json),
   `vocab.json`, and `merges.txt`: these files, not a generic description, define
   required behavior and special tokens.
3. [safetensors format specification](https://github.com/huggingface/safetensors#format):
   implement the small file format with checked offsets and compare against the
   official Rust/Python implementation.
4. [GGUF specification](https://github.com/ggml-org/ggml/blob/master/docs/gguf.md):
   defer until quantization and llama.cpp parity work.

The tokenizer is a correctness component. A one-token discrepancy changes every
subsequent activation, so give it golden and randomized differential tests.

## 6. CPU architecture and performance — work after correctness

1. *Computer Systems: A Programmer's Perspective*, chapters 5 and 6, for program
   optimization, caches, locality, and memory hierarchy. Use a library copy if
   available; it is a book, not required project tooling.
2. [Algorithmica High Performance Computing](https://en.algorithmica.org/hpc/):
   work through computer architecture, memory, SIMD, and profiling sections.
3. [Intel optimization manuals](https://www.intel.com/content/www/us/en/developer/articles/technical/intel-sdm.html):
   use as a reference for caches, vectorization, and instruction behavior even on
   x86-64 generally; validate AMD-specific behavior by measurement.
4. [AMD optimization guides](https://www.amd.com/en/search/documentation/hub.html):
   select the current guide for Zen 3/Zen 4 when tuning those exact machines.
5. Rust [`std::arch`](https://doc.rust-lang.org/stable/std/arch/index.html): learn
   runtime feature detection and target-feature safety. Stable `std::arch`
   intrinsics are the final low-level tool; portable `std::simd` remains unstable
   as of this roadmap's research date.
6. [Rayon documentation](https://docs.rs/rayon/latest/rayon/): use a persistent
   pool and coarse work units; measure scheduling overhead.
7. [Criterion.rs book](https://bheisler.github.io/criterion.rs/book/): learn
   warmup, black boxes, throughput, noise, baselines, and profiling mode.
8. [Linux perf documentation](https://perf.wiki.kernel.org/): learn `perf stat`,
   `perf record`, call graphs, cycles, instructions, branches, and cache events.

Key lesson: batch-1 decode mostly performs matrix-vector products and repeatedly
streams weights; prefill offers matrix-matrix work with much more data reuse.
They require different kernels and benchmark suites.

## 7. Quantization — later

Read in increasing complexity:

1. llama.cpp/ggml's simple block quantization layouts and reference kernels.
2. [LLM.int8()](https://arxiv.org/abs/2208.07339) for outliers and mixed precision.
3. [GPTQ](https://arxiv.org/abs/2210.17323) for post-training weight quantization.
4. [AWQ](https://arxiv.org/abs/2306.00978) for activation-aware weight-only
   quantization.

Implementing the papers' quantizers is optional. First understand packing and a
simple symmetric format. Quantization changes storage, kernels, numerical error,
and quality evaluation simultaneously, so isolate each concern in tests.

## 8. GPU and multi-GPU — much later

1. [CUDA Programming Guide](https://docs.nvidia.com/cuda/cuda-programming-guide/):
   work Parts 1–2, then performance and multi-GPU portions of Part 3. Learn grids,
   blocks, warps, coalescing, shared memory, occupancy, streams, and events.
2. [CUDA Best Practices Guide](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/):
   use after the first correct kernels.
3. [Programming Massively Parallel Processors](https://www.elsevier.com/books/programming-massively-parallel-processors/hwu/978-0-323-91231-0):
   a strong structured textbook if the team prefers exercises.
4. [FlashAttention](https://arxiv.org/abs/2205.14135): read after implementing
   correct attention and understanding the GPU memory hierarchy.
5. [NCCL collectives](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/usage/collectives.html):
   understand all-reduce, all-gather, reduce-scatter, ranks, and ordering.
6. [Megatron-LM paper](https://arxiv.org/abs/1909.08053): study tensor-parallel
   partitioning of attention and MLP matrices.
7. [ROCm compatibility matrix](https://rocm.docs.amd.com/en/latest/compatibility/compatibility-matrix.html):
   check exact GPU/OS support immediately before AMD work; support changes.

Do not begin GPU work through a high-level Rust compute abstraction if the goal
is to learn GPU execution. A thin, replaceable CUDA FFI/backend is more explicit.
After understanding CUDA, a Vulkan compute backend can be evaluated for broader
consumer AMD support.

## 9. Inference serving — optional final track

1. [PagedAttention/vLLM paper](https://arxiv.org/abs/2309.06180): KV-cache memory
   management and continuous serving throughput.
2. [vLLM distributed inference guide](https://docs.vllm.ai/en/latest/serving/distributed_serving.html):
   inspect current tensor/pipeline parallel deployment behavior.
3. [llama.cpp](https://github.com/ggml-org/llama.cpp): study only after building
   a baseline to avoid turning the project into a translation exercise.
4. [`llama-bench`](https://github.com/ggml-org/llama.cpp/tree/master/tools/llama-bench):
   use its separate prompt-processing and text-generation modes and note that it
   excludes tokenization and sampling time.

vLLM is a serving-throughput target, especially on GPUs. llama.cpp is the fairer
first comparator for batch-1 CPU inference.

## What not to study yet

- backpropagation derivations and optimizers;
- distributed training, FSDP, ZeRO, or gradient checkpointing;
- mixture-of-experts routing;
- FlashAttention before ordinary attention works;
- PagedAttention before a simple contiguous KV cache works;
- async Rust before there is a server;
- exotic sub-4-bit formats before Q8/Q4 correctness;
- architecture patterns without a demonstrated second implementation.
