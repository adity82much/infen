# Qwen3-1.7B: setup and local validation

## Model and safe launch settings

- Official model: `Qwen/Qwen3-1.7B`, revision
  `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e`.
- Download: about 4.1GB across two safetensors shards and matching assets.
  The extra tied output head in the checkpoint is checked, not loaded twice
  into GPU weights.
- Target: Windows, RTX 3050 **6GB Laptop GPU**, 32GB system RAM.
- Initial policy: packed BF16, FP32 arithmetic/KV, context 2048, 128 output
  tokens, non-thinking chat format, greedy selection, no speculation.
- The working Qwen3-0.6B checkpoint and default launcher are unchanged.

```powershell
python .\tools\reference\download_checkpoint.py
cargo build --locked --release --features vulkan --bins -j 2
powershell -NoProfile -ExecutionPolicy Bypass -File .\tools\run-gpu.ps1 -ModelSize 1.7B -Context 2048 -MaxNewTokens 128
```

The downloader resumes bounded range requests and verifies the pinned hashes.
Rerun it after a network interruption; completed final files are not silently
replaced. `--verify-only` verifies all assets again without downloading.

## Loader changes

- Read a single `model.safetensors` or an index plus its shard files. A single
  file takes precedence if both are present.
- Borrow each shard's validated tensor data without copying all shard payloads
  into a new combined file/buffer.
- Validate unique index keys, local shard filenames, actual file ownership,
  complete tensor inventory, optional total payload size, and all existing
  safetensors/dtype/shape/tied-head checks.
- Reject path traversal, wrong shard mappings, missing or unindexed tensors,
  duplicate tensors, truncated files and mismatched tied heads.
- Release the checkpoint byte buffers before GPU upload; retain the original
  host-f32 materialization pipeline. Direct BF16-to-GPU streaming is not added.
- Add `-ModelSize 1.7B`; `-Model DIRECTORY` still accepts an explicit path.

## Validation and measurement status

The final regular test run passed **254 tests**, with zero failures. Five local-only
downloader tests also passed. All **ten RTX 3050 GPU differential/lifecycle tests**
passed, including projection widths 2048 and 6144 (new 1.7B dimensions) without
relaxing numerical tolerances. The rebuilt release engine also ran the original
0.6B checkpoint successfully with the old single-file loader path.

The instrumented 0.6B smoke run at context 2048 returned a three-bullet answer,
stopped on EOS, and sampled 2888 MiB whole-device usage versus 1033 MiB before
loading. These measurements include unrelated display/driver allocations and
are not exact per-model memory requirements. Windows reported the laptop was
**on battery** during this check; its throughput is not compared with older
AC-powered benchmarks.

## Verified download and real 1.7B execution

The download completed and all **11 files** passed the pinned size/hash checks.
The receipt is `checkpoints/Qwen3-1.7B/70d244cc86ccca08cf5af4e1e306ecf908b1ad5e/infen-verified-assets.json`.
Initial network timeouts/resets/DNS failures were recovered using resumable
64MiB requests. Both official weight files match their published LFS SHA-256:

- First shard: `169ad53ec313c3a34b06c0809216e4fc072cce444a5d4ff2b59690d064130ed5`
- Second shard: `912becff8d60672aa8628ef08c05898d9adf17c2ad4ae3caf99b065622fdeff9`

The real model loaded on Vulkan adapter **0**, NVIDIA GeForce RTX 3050 6GB
Laptop GPU, driver 591.66, with packed BF16 weights. A non-thinking chat prompt
of **39 tokens** requested 128 output tokens at context 2048. It generated a
three-bullet answer, stopped normally on EOS `151645`, and exited successfully.
Windows reported **AC power** before this successful run.

| Sampled whole-device GPU memory | MiB |
| --- | ---: |
| Before model loading | 1145 |
| Highest observed sample | 4925 |
| Difference from baseline | 3780 |
| Total device memory | 6144 |

These values include display/driver allocations and other applications. The
roughly 1219MiB remaining at the observed peak is not a guaranteed budget for
larger contexts or concurrent sessions. Begin with context 2048.

Independent header inspection found 311 checkpoint tensors. Reusing the tied
head gives an estimated resident weight payload of **3281.973MiB** (BF16
matrices plus FP32 normalization vectors), before allocator/driver overhead.
The FP32 KV payload at context 2048 is **448MiB**. The approximately 4.1GB
download includes the redundant head and is not the resident GPU weight size.

This instrumented run reported loading 41.536s, prefill 2.235s and decode
14.98 tok/s (50 timed token transitions). Do **not** use its sampled/instrumented
timing as the clean warmed benchmark or compare it with the earlier battery
0.6B run. A first memory-monitoring attempt was aborted by a `nvidia-smi`
timeout before loading finished; optional telemetry errors now do not stop
generation. The successful retry had no telemetry errors.

### One illustrative answer, not a quality benchmark

Prompt: “Explain how a CPU and a GPU differ in three short bullet points.”
The 1.7B answer distinguished general logic from parallel workloads, but its
last bullet claimed CPUs are typically faster and less power-efficient than
GPUs. That generalization is unreliable without a workload comparison. The
0.6B answer also overgeneralized CPU speed. Neither sample proves a universal
quality improvement; model outputs still require task-specific evaluation.

## Completed warmed comparison

Both models ran sequentially on the RTX 3050 with the identical 39-token
non-thinking prompt, BF16 weights, context 2048, chunk 64, no speculation,
two warmups and three measured trials. AC power was reported at the start.
The benchmark resets and reuses its session and checks identical generated IDs
across all warmups/trials **within each model**.

| Model | Load (s) | Prefill median (ms) | Decode median (tok/s) | Observed decode range (tok/s) |
| --- | ---: | ---: | ---: | ---: |
| Qwen3-0.6B BF16 | 9.968 | 440.634 | 27.827 | 27.054–28.042 |
| Qwen3-1.7B BF16 | 39.121 | 1257.855 | 11.967 | 9.356–14.574 |

These are **fixed-length** performance tests: `infen_bench` requests all 128
output tokens and does not stop at EOS in this configuration. Each trial times
127 decode transitions after the first token. Both models emitted EOS earlier
and then continued; do not interpret the post-EOS continuation as the visible
chat reply or use this run to assess answer quality. The ordinary CLI/chat
smoke check stopped correctly on EOS.

The 1.7B run showed substantial trial-to-trial slowdown. Thermal/power/OS
variation was not fully controlled, so approximately 12 tok/s is the median of
this run, not a guaranteed sustained rate. Three trials are also insufficient
for reliable tail-latency claims. No repeatability study or independent oracle
parity is implied. The practical trade-off is more model capacity with clearly
higher load time and lower output pace in the current engine; 0.6B remains the
default and the fast development baseline.

Raw logs: `target/qwen3-0.6b-comparison.log`,
`target/qwen3-1.7b-comparison.log`, and
`target/qwen3-model-comparison-settings.json`.

The initial comparison-wrapper failure was a Windows PowerShell 5.1 issue:
redirected normal native stderr became a terminating `NativeCommandError` under
`$ErrorActionPreference = 'Stop'`. The comparison now uses Python's standard
library to capture the executable's stdout/stderr directly; model/engine
numerical code was not changed for this fix. `compare-models.ps1` is a thin
launcher for that runner.

For reproducible checks after download:

```powershell
python .\tools\measure-gpu-memory.py --model-size 1.7B
powershell -NoProfile -ExecutionPolicy Bypass -File .\tools\compare-models.ps1
```

The memory check samples **whole-device** usage through `nvidia-smi`, including
display/driver and other processes. Its peak is sampled, not an exact allocation
bound, and its instrumented timing is not the throughput benchmark. The model
comparison runs sequentially with identical input text and fixed settings;
it generates a fixed token budget even after EOS. Laptop power,
temperature and background activity remain sources of variation.

Logs and receipts are local under `target/` and the separate model directory.
This setup does not establish independent full-checkpoint Python-oracle parity,
a broad model-quality evaluation, or support for untied output-head models.
