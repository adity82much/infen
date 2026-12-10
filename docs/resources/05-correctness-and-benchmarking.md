# Correctness and benchmarking

An inference engine can produce plausible text while being wrong. Correctness is
defined numerically at operation boundaries; performance is defined through a
reproducible workload and measurement protocol.

## Reference hierarchy

Use independent references at increasing scale:

1. Hand-computed tiny examples.
2. NumPy operation fixtures.
3. PyTorch/Hugging Face intermediate activations.
4. Official tokenizer and checkpoint metadata.
5. End-to-end Hugging Face logits and token IDs.
6. llama.cpp output/performance after a matching GGUF path exists.

Do not use the Rust scalar kernel as the only oracle for the Rust SIMD kernel if
both share indexing logic. Cross-language fixtures catch shared assumptions.

## Fixture contract

Every fixture records:

- generator script commit;
- Python, NumPy, PyTorch, and Transformers versions;
- model repository and immutable revision;
- hashes of relevant model/tokenizer files;
- operation name, input shapes, dtype, and layout;
- prompt/token IDs and model configuration;
- absolute/relative tolerance and why it is appropriate.

Keep small fixtures in Git. Download the full model outside Git and verify hashes.
Never commit multi-gigabyte weights.

## Test pyramid

### Unit tests

- checked shape/stride/offset arithmetic;
- BF16/F16 conversions including zeros, subnormals, infinities, and NaNs;
- stable softmax at extreme values;
- RMSNorm, SiLU/SwiGLU, RoPE, attention, sampling;
- byte-level BPE and special-token handling;
- cache append/reset/capacity behavior;
- malformed safetensors headers and offsets.

### Property/differential tests

- random small tensor shapes against NumPy;
- encode/decode invariants over arbitrary Unicode text;
- scalar versus SIMD for awkward lengths and alignments;
- cached decode versus full-prefix recomputation;
- quantize/dequantize error bounds;
- single-device versus partitioned execution.

### Integration tests

- load a tiny fixture checkpoint;
- one Qwen layer against exported activations;
- full Qwen3-0.6B logits for a small fixed prompt suite;
- deterministic generation for 32+ tokens;
- failed load leaves no partially usable model/session.

## Comparing floating-point arrays

Report all of:

```text
max_abs = max(abs(actual - reference))
max_rel = max(abs(actual - reference) / max(abs(reference), floor))
mean_abs
argmax of max_abs, with actual/reference values
cosine similarity where useful
top-k logit IDs and values
```

A single global epsilon is inadequate. Reductions accumulate more error than
elementwise operations; quantized paths need a quality contract in addition to
numeric closeness. Define tolerances empirically from the reference dtype and
operation depth, then document them rather than widening until tests pass.

## Debugging a divergent model

Bisect in execution order:

1. token IDs and positions;
2. embedding row;
3. pre-attention RMSNorm;
4. Q/K/V projections;
5. per-head Q/K normalization;
6. RoPE;
7. scores, causal mask, and softmax;
8. attention value reduction and output projection;
9. first residual;
10. pre-MLP norm, gate/up, activation/product, down projection;
11. second residual;
12. final norm and logits.

Use `T=1`, then `T=2`, then a short prompt. `T=1` removes most causal-attention
complexity; `T=2` exposes masking and position mistakes.

## Benchmark taxonomy

### Kernel microbenchmarks

Benchmark actual model shapes, plus boundary cases:

- dot and GEMV for projection/LM-head dimensions;
- GEMM for prefill token counts 1, 8, 32, 128, 512;
- RMSNorm at widths 128 and 1,024;
- RoPE for 16/8 heads;
- attention at context depths 32–2,048;
- quantized dot by block size.

Report latency, useful operations/s where meaningful, and bytes/s. Prevent dead
code elimination and separate setup/allocation from the timed loop.

### End-to-end modes

- **Load:** parse/map/pack time and peak RSS.
- **Tokenize:** input bytes/s and latency.
- **Prefill:** prompt tokens/s at fixed lengths.
- **TTFT:** tokenize + prefill + first sample, clearly defining boundaries.
- **Decode:** generated tokens/s and p50/p95 ms/token at fixed cache depths.
- **Memory:** mapped bytes, resident bytes, scratch peak, KV bytes/token.

Warm up before timing. Use repeated trials and report distribution, not the best
run. Pin thread count and record whether SMT is used. Laptop tests must record
power mode, plugged-in state, temperature/thermal throttling, and clock behavior.

## Benchmark manifest

Every saved result should include:

```text
timestamp and Git commit
model ID, immutable revision, quantization, file hash
prompt/generation lengths and batch size
CPU/GPU exact names, RAM, memory channels/speed
OS, kernel, compiler, Rust version
build profile and target features
thread count, affinity, SMT, power governor
mean/median/stddev or percentiles
correctness suite result
```

## Tools and sequence

1. Criterion: stable kernel comparisons and parameter sweeps.
2. `/usr/bin/time -v`: wall time and peak RSS.
3. `perf stat`: cycles, instructions, IPC, branches, cache events, task clocks.
4. `perf record`/flamegraph: attribution to functions/call stacks.
5. Compiler optimization remarks and assembly inspection: determine whether loops
   vectorized and whether bounds checks/copies remain.
6. GPU events and Nsight tools later: host wall-clock alone mismeasures async work.

Profile a release build with debug symbols. Do not profile `cargo test` harness
overhead and mistake it for inference.

## Fair comparisons

### llama.cpp

Match model weights/quantization, prompt tokens, context, batch, threads, CPU
features, sampling exclusion, and warmup. `llama-bench` explicitly separates
prompt processing (`pp`) and text generation (`tg`) and does not include
tokenization or sampling, so present both equivalent core numbers and your own
end-to-end numbers. See the official
[`llama-bench` documentation](https://github.com/ggml-org/llama.cpp/tree/master/tools/llama-bench).

### vLLM

Do not present batch-1 CPU comparisons as a meaningful contest. vLLM targets GPU
serving, batching, and KV-cache management. Compare only after the engine has a
GPU serving workload, and match request distribution, concurrency, input/output
lengths, dtype/quantization, latency constraints, and hardware.

## Performance acceptance template

For each optimization PR, require:

```text
Hypothesis:
Profiler evidence:
Changed kernel/layout:
Correctness evidence:
Microbenchmark before/after:
End-to-end before/after:
Hardware and build manifest:
Tradeoffs (memory, portability, complexity):
```

An optimization that improves an isolated kernel but regresses decode or makes
the scalar path unverifiable should not be merged without an explicit reason.
