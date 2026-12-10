# RTX 3050 laptop: local optimization and validation

## Hardware and recommended launch

Measured on Windows, NVIDIA GeForce RTX 3050 **6GB Laptop GPU**, Vulkan adapter
**0**, device `0x25ec`, driver **591.66**, AMD Ryzen 5 7235HS (4 cores / 8
logical processors). The laptop reported AC power and 100% battery. These are
local measurements, not predictions for other GPUs or power/thermal conditions.

The pinned Qwen3-0.6B revision is
`c1899de289a04d12100db370d81485cdf75e47ca`.

```powershell
cargo build --locked --release --features vulkan --bins -j 2
powershell -NoProfile -ExecutionPolicy Bypass -File .\tools\run-gpu.ps1
```

The launcher selects the exact RTX 3050 and retains lossless packed **BF16** as
the default, with context 2048 and a 256-token reply budget for chat. Matrix
weights occupy approximately 1137 MiB; KV, scratch, driver allocations and host
loading memory are additional. This is Vulkan FP32 arithmetic, not CUDA/Tensor
Core inference.

## Update (2026-11-01): 4-row projections, vec4 weight loads, one compute pass

Profiling Qwen3-1.7B decode showed ~12 ms of CPU command recording and ~88 ms of
GPU time per token; disabling only the per-layer GEMV dispatches cut a token to
~11 ms, while the vocabulary head (four 64-lane rows per 256-thread workgroup)
was already cheap. Three changes followed:

- Layer projections use the head kernel's four-rows-per-workgroup layout, and
  the batched prefill GEMM now uses the same layout.
- Weight buffers are padded to 16 bytes and read as `vec4<u32>`: one load fetches
  eight BF16 (or four f32) weights. Q8/Q4 keep the scalar decode path.
- All dispatches of a submission are recorded into a single compute pass
  (wgpu still inserts the storage barriers between dispatches).

All ten RTX 3050 Qwen shader tests and the regular suite pass unchanged.
Same prompt (25 tokens), BF16, context 2048, chunk 64, 64 new tokens, one warmup,
three trials, AC power:

| Model | Decode before (tok/s) | Decode after (tok/s) | Prefill before (ms) | Prefill after (ms) |
| --- | ---: | ---: | ---: | ---: |
| Qwen3-1.7B | 9.18 | 34.84 | 786.6 | 304.9 |
| Qwen3-0.6B | 27.8 (earlier run) | 72.46 | — | 123.5 |

## Changes

- Completed the existing two-accumulator GEMV edit: combine `sum0 + sum1`
  instead of referencing an undefined `sum`. The supplied `infen.exe` ran, but
  the supplied newer benchmark executable failed shader parsing.
- Project four vocabulary rows per 256-invocation workgroup, with an independent
  64-lane reduction for each row. Preserve the reduction order, global shard
  offsets, lowest-ID tie breaking, and masked tail rows reaching all barriers.
- Mark matrix-weight binding 5 read-only. Greedy reduction output uses binding
  2 instead; token IDs are bitcast into that buffer without arithmetic, then
  copied/read back as raw u32 bits. Stored weights and accumulation remain unchanged.
- Add an explicit hardware adapter override for the ignored Qwen unit tests.
  Extend projection tests to single-token GEMV and widths through 3072, including
  odd/tile-tail widths. Use f64 reference dots to avoid long serial-f32 reference
  accumulation error, retaining the existing `2e-5 + 2e-5 * abs(expected)` tolerance.
- Expose benchmark/context/token/speculation controls in `tools/run-gpu.ps1`.

Original shader/Rust sources and supplied binaries were preserved under
`target/`; named benchmark snapshots separate the fixed baseline, four-row head,
and read-only-weight variants. No checkpoints or dependencies were changed.

## Matched warmed benchmark

Prompt: `The capital of France is` (5 tokens). Context/chunk 512, 64 new
tokens, two warmups, seven trials, reset/reused sessions. Throughput counts
emitted tokens after the first token. GPU workloads run serially. The final
paired run below did not overlap compilation or tests. OS activity and laptop
clock/thermal variation are not fully controlled, so small
differences should be remeasured rather than treated as guaranteed improvements.

| Variant | Weight format | Prefill p50 (ms) | Decode p50 (tok/s) |
| --- | --- | ---: | ---: |
| Fixed two-accumulator baseline | BF16 | 76.395 | 27.800 |
| Four-row head + read-only weights (final) | BF16 | 73.228 | 28.455 |

The final pair measured about **2.4%** faster decode and **4.1%** lower prefill
latency, with identical 64-token output. Earlier fixed/head-only runs measured
24.300/25.558 tok/s (5.2%), illustrating run-to-run variation; do not claim a
large sustained speedup from the first cold run. A separate final-code F32 run
measured 24.321 tok/s versus BF16 28.072 tok/s. Those runs were not all isolated
from compilation, so the clean pair above is the primary comparison.

A representative non-thinking chat prompt (53 tokens), context 2048, 64 new
tokens, two warmups and three trials measured:

| Final BF16 chat variant | Prefill p50 (ms) | Decode p50 (tok/s) |
| --- | ---: | ---: |
| Ordinary greedy | 636.442 | 27.062 |
| N-gram speculation | 636.509 | 28.217 |

Both chat variants emitted identical token IDs. The user message was: “Explain
how a GPU differs from a CPU and why GPUs are useful for neural network
inference. Give three short bullet points.” The prompt used the Qwen chat
template, a concise helpful system instruction, and an empty completed thinking
block. Speculation remains optional: an earlier repetitive-prompt test improved
25.558 to 28.032 tok/s, while a subsequent read-only-weight run regressed from
28.072 to 27.048 tok/s. Its benefit is workload- and condition-dependent.
These checks are not independent full-checkpoint oracle parity or a general
model-quality assessment.

An earlier five-trial weight-format sweep measured F32 20.991, BF16 22.596,
Q8 17.341, and Q4 21.457 tok/s. That sweep overlapped compilation and had higher
variance, so it is only preliminary selection evidence. Q4 produced substantially
different text; smaller storage did not establish a speed or quality advantage.
Do not make lossy Q8/Q4 the default based on these results.

Logs are `target/rtx3050-fixed-*.log`, `target/rtx3050-compare-*.log`,
`target/rtx3050-head4-speculative.log`, `target/rtx3050-readonly-*.log`,
`target/rtx3050-final-*.log`, and `target/rtx3050-chat-speculative-*.log`.

## Correctness

All **236 regular tests** passed with all targets/features enabled, as did the
opt-in pinned-checkpoint tokenizer corpus test. Logs are
`target/rtx3050-tests.log` and `target/rtx3050-tokenizer-tests.log`.

The ten explicitly selected Qwen Vulkan tests passed on adapter 0. They exercise
scalar/dequantized reference logits, projection tails in all four weight formats,
batched verification, shard/tile tails, greedy ties, reset/independent sessions,
transactional failure/retry, RoPE, and attention through context 4096.
Measured maximum absolute errors: attention **4.7125e-7**, RoPE **5.36263e-4**,
within the existing respective tolerances of `2e-4` and `1e-3`.

```powershell
$env:INFEN_TEST_VULKAN_ADAPTER = '0'
cargo test --locked --release --features vulkan --lib backend::vulkan::qwen::tests -- --ignored --test-threads=1 --nocapture
Remove-Item Env:INFEN_TEST_VULKAN_ADAPTER
```

Hardware tests are opt-in and fail if the requested adapter is unavailable.
Software validation remains the default when that variable is unset. Independent
full-checkpoint Python-oracle validation and Radeon measurements were not run.

## Reproduce performance

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\tools\run-gpu.ps1 -Mode Benchmark -Weights bf16 -Trials 7 -Warmups 2 -Context 512 -MaxNewTokens 64
powershell -NoProfile -ExecutionPolicy Bypass -File .\tools\run-gpu.ps1 -Mode Benchmark -Weights bf16 -Trials 7 -Warmups 2 -Context 512 -MaxNewTokens 64 -SpeculativeNgram
```

Use `-Prompt 'your representative prompt'` to evaluate speculation on actual
workloads. Keep the laptop plugged in; do not benchmark during builds, gaming,
or another GPU workload. Loading includes checkpoint conversion/upload and shader
creation, and is separate from warmed inference. No system power settings,
drivers, or clock limits were changed.
