# CPU and Vulkan optimization results (2026-10-03)

## Scope and invariants

No TUI, CLI (`src/bin/infen.rs`), Cargo manifest, Git initialization, or commits.
The pre-existing work was preserved, including the unfinished Vulkan dispatch
arena. All command outputs and Cargo caches used for this task are in `target/`.
No Radeon hardware measurements are available on this server.

* CPU optimized dots use safe bounded eight-element chunk iterators. Four token
  specializations share each weight row without runtime token indexing or a full
  copied weight layout. The old eight-lane sum and scalar tail are bit-identical.
* CPU threaded and optimized attention partition independent query/head outputs
  on the persistent pool. Scalar QK, softmax, and value accumulation order remains
  unchanged. Complete input/shape checks precede output writes. Four reusable
  score rows bound scratch to `4 * capacity * sizeof(f32)` (32 KiB at 2048), with
  scalar fallback for small operations or one worker. Scalar remains the oracle.
* Vulkan dispatch uses session-local bind groups and aligned parameter pages of
  1024 slots. CPU staging is reused, with one queue upload per used page. Every
  dispatch, including multiple tiles, has a distinct dynamic offset. The cursor
  resets per submission, not per tile. Metadata cannot be overwritten while a
  failed completion leaves a submission pending. Arena size is the largest
  submission encountered, not the number of token positions ever processed.
* Persistent combined status/logit or status/token readbacks schedule mapping
  before the completion wait, needing one map/poll rather than a completion wait
  followed by two separate maps/polls. All mappings unmap on success/error.
* Vulkan output modes distinguish cache-only, last logits, last greedy, and all
  greedy. Ordinary prefill skips unobservable final-row vocabulary work; diagnostic
  logits skip argmax. Verification retains all rows. Shard offsets and lowest-ID
  ties remain unchanged. This can remove up to seven rows of final-tile arithmetic;
  it is **not** an eightfold reduction in weight traffic or whole-model latency.
* GPU RoPE prepares one factor pair per frequency/token/tile and reuses it for
  Q/K across every head/layer. Qwen3-0.6B computes 64 instead of 43,008 factor pairs
  per token; shader angle division and split-half layout are preserved.
* Vulkan KV is layer-sharded. At context 4096, Qwen3-0.6B bindings are 32 MiB
  each, with unchanged total 896 MiB. Checked dimensions and transaction visibility
  are preserved. A failed forward does not publish candidate KV positions.
* `checkpoint_parity` now declares its required sampler module and builds with
  all features. The repository's reference manifest has no exported cases, so
  external/full-checkpoint oracle parity cannot be claimed.
* `infen_bench` resets/reuses the same session for warmups/trials by default,
  prints generated IDs and setup time, and offers `--cold-sessions` for the old
  fresh-session behavior. Session construction/reset is outside inference timing.

## Validation and timing

CPU: portable `cargo --release` defaults, no `target-cpu=native` or unsafe SIMD.
Compiler identity is retained in `target/optimizer-compiler.log`. In one matched
process, three rounds compare frozen old lane loops with new loops (1024 matrix
rows; three warmups; 50 GEMV and 10 tile/attention repeats). Median milliseconds:

| Kernel | Shape | Old/scalar | New | Ratio |
| --- | --- | ---: | ---: | ---: |
| Dot | 1024 rows × 1024 | 0.8474 | 0.2828 | 3.00× |
| Dot | 1024 rows × 3072 | 2.5468 | 0.8086 | 3.15× |
| Four-token tile | 1024 rows × 1024 | 5.7143 | 1.2531 | 4.56× |
| Four-token tile | 1024 rows × 3072 | 14.5100 | 3.5850 | 4.05× |
| Attention, 16 Q / 8 KV heads, dim 128 | 1 query / 64 KV | 0.2179 | 0.2113 | small-op fallback |
| Same attention | 1 query / 512 KV | 1.7075 | 1.1270 | 1.52× |
| Same attention | 1 query / 2048 KV | 11.9461 | 5.4458 | 2.19× |
| Same attention | 64 queries / 512 KV | 82.1064 | 21.4175 | 3.83× |

Attention uses four workers. These are **kernel** ratios, not whole-model speedups.
Round-to-round variation is visible in `target/optimizer-kernel-bench.log`; CPU
affinity, thermal state and unrelated host activity were not controlled.

Explicit serial Vulkan validation passed **11 tests** on **llvmpipe Mesa
26.0.8, LLVM 21.1.8** (CPU software adapter). New coverage includes two parameter
pages in one multi-tile submission, stable-position bind reuse, failures/retry,
independent sessions, prefixes and lengths 1/2/7/8/9/16/17, diagnostic/greedy/all-row
head modes, shard/stripe ties, packed projection widths 1/31/32/33/63/64/65/70,
RoPE positions 0/1/511/2047/4088/4095, and layer-sharded attention contexts
1/63/64/65/128/512/2048/4096 with dimension 70. Maximum absolute error against
scalar was **0.0003284812** for long-position RoPE and **0.00000052014366** for
long-context attention. Software output is in `target/optimizer-vulkan-tests.log`.
Existing ignored fixtures had too-small model position limits and an incorrect
unsharded quantization reference; those tests were corrected without loosening
their numeric tolerances.

Reproduction from the repository root (all caches/build/logs stay in the repo):

```sh
export CARGO_HOME="$PWD/target/cpu-investigator-cargo"
export CARGO_TARGET_DIR="$PWD/target/optimizer"
export TMPDIR="$PWD/target"
export XDG_CACHE_HOME="$PWD/target/xdg-cache"
export MESA_SHADER_CACHE_DIR="$PWD/target/mesa-cache"
cargo test --all-targets --all-features --offline
cargo test --lib --features vulkan backend::vulkan --offline -- --ignored --test-threads=1 --nocapture
cargo build --release --all-features --bins --offline
cargo test --release --all-features --lib --offline kernel::threaded::tests::matched_cpu_kernel_benchmark -- --ignored --test-threads=1 --nocapture
cargo test --release --all-features --lib --offline model::qwen3::tests::full_checkpoint_cpu_dispatch_differential -- --ignored --test-threads=1 --nocapture
```

All-target/all-feature debug **and release** validation passed **224 tests** (133 library,
81 checkpoint-runner, 8 CLI, 2 benchmark), with explicit opt-in tests ignored.
Default-feature all-target validation also passed **142 tests**.
Release all-feature binaries, including `checkpoint_parity`, build successfully.

The full-checkpoint CPU differential passed for threaded/4 and optimized/1/4/8:
threaded logits are bit-identical to scalar; maximum optimized absolute logit
error is **0.00004625**, within the existing final-logit fixture contract
`2e-4 + 2e-4 * abs(reference)`. All four greedy IDs match:
`[264, 43582, 15494, 1380]`. See `target/optimizer-checkpoint-tests.log`.
This uses only the pinned checkpoint in this repo and scalar Rust reference,
**not an independently exported PyTorch oracle**.
`auto` stays exact-order threaded CPU; no default weight representation changed.

### Matched end-to-end CPU comparison

The investigation's frozen executable is
`target/cpu-investigator/release/infen_bench`; the new comparison executable is
`target/optimizer-cpu/release/infen_bench`. Both use default CPU-only features,
the same release profile/compiler and empty Rust flags. The new benchmark uses
`--cold-sessions` here to match the old executable's fresh-session trials.
Compiling `--all-features` binaries is a separate validation, not a build-setting
change hidden in this comparison.

```sh
CARGO_TARGET_DIR="$PWD/target/optimizer-cpu" cargo build --release --bin infen_bench --offline
target/cpu-investigator/release/infen_bench checkpoints/Qwen3-0.6B/c1899de289a04d12100db370d81485cdf75e47ca 'The capital of France is' 3 optimized 4 --context 64 --chunk 64 --max-new-tokens 4 --warmups 1
target/optimizer-cpu/release/infen_bench checkpoints/Qwen3-0.6B/c1899de289a04d12100db370d81485cdf75e47ca 'The capital of France is' 3 optimized 4 --context 64 --chunk 64 --max-new-tokens 4 --warmups 1 --cold-sessions
```

The short sweep repeats threaded/optimized with 4/8 workers, then reverses
old/new process order in a second sweep (six measured trials per combination).
The longer prompt is six space-separated repetitions of
`The capital of France is Paris.`, capacity 128, chunk 64, four workers and the
same generation/trial/warmup settings (three trials). Runs are sequential, not
concurrent with builds, correctness tests or kernel timing. Raw commands/results
are retained in `target/optimizer-e2e-*.log` and pooled numeric results in
`target/optimizer-e2e-results.json`.

Pooled medians (milliseconds and generated decode tokens/s; first sampled token
excluded from decode). Short cases have six trials; 42-token cases have three:

| Prompt tokens | Backend / workers | Old prefill ms | New prefill ms | Old decode tok/s | New decode tok/s |
| ---: | --- | ---: | ---: | ---: | ---: |
| 5 | threaded / 4 | 672.081 | 673.571 | 5.699 | 5.851 |
| 5 | optimized / 4 | 836.151 | 264.274 | 6.358 | 10.198 |
| 5 | threaded / 8 | 421.949 | 427.001 | 7.747 | 7.852 |
| 5 | optimized / 8 | 796.750 | 238.245 | 6.078 | 10.253 |
| 42 | threaded / 4 | 5123.999 | 5119.723 | 5.487 | 5.534 |
| 42 | optimized / 4 | 5714.989 | 1653.622 | 5.639 | 8.325 |

Against its own frozen optimized baseline, optimized prefill improves
**3.16–3.46×** and decode **1.48–1.69×**. Threaded controls are approximately
unchanged, with considerable eight-worker run-to-run variation. These are short
decode samples on this host, not Ryzen/laptop thermal or long-context acceptance.
Although the new optimized path wins these workloads, `auto` remains threaded
pending broader, longer, target-machine comparisons.

Reset/reused-session smoke timing (separate workload, no matched old baseline):
optimized/4, 5 prompt tokens, 8 new tokens, two warmups and three trials passes
stable-ID checks; prefill p50 **223.389 ms**, seven-step decode **9.514 tok/s**.
See `target/optimizer-reused-session-bench.log`. This confirms the default harness
reuses sessions correctly; it must not be compared as a matched speedup against
the four-new-token cold-session table above.

## Laptop validation commands (not executed as Radeon measurements here)

```sh
target/optimizer/release/infen devices
target/optimizer/release/infen_bench checkpoints/Qwen3-0.6B/c1899de289a04d12100db370d81485cdf75e47ca 'The capital of France is' 7 vulkan INDEX --context 512 --chunk 128 --max-new-tokens 64 --warmups 2 --weights f32
target/optimizer/release/infen_bench checkpoints/Qwen3-0.6B/c1899de289a04d12100db370d81485cdf75e47ca 'The capital of France is' 7 vulkan INDEX --context 512 --chunk 128 --max-new-tokens 64 --warmups 2 --weights bf16
```

Use the RX 6700S adapter's numeric index, and repeat with `--cold-sessions` to
separate arena cold-start from reuse. `--context` sets capacity only: to measure
attention at actual 512/2048/4096 committed lengths, supply sufficiently long
prompts and report the printed `prompt_tokens`, not just capacity. Hardware
benchmarks reject software adapters. Record Mesa/kernel, power mode, temperatures
and matching generated IDs; do not treat Q8/Q4 as lossless baseline replacements.

## Remaining work

Actual RX 6700S full-checkpoint logits/greedy parity and warmed f32 versus exact
BF16 throughput; independent reference exports; longer CPU end-to-end workloads;
packed whole-word decode/scale reuse; long-context tiled or online-softmax GPU
attention; operation-specific layouts and measured fusion/scheduling tuning.
Software Vulkan primitive tests are correctness evidence, not GPU speed evidence.
The software suite must run serially; concurrent-driver reliability is unproven.
