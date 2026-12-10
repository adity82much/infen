# infen

a local llm inference engine written in rust, with its own cpu kernels,
vulkan compute backend, and a full-screen chat tui in the same executable.
starts with qwen3-0.6b; a separately pinned qwen3-1.7b checkpoint is also supported
and has run on the local rtx 3050 6 gb laptop gpu.

no api server, account, python runtime, or separate chat harness is needed to run
the engine. download model assets once, then run inference locally.

## what is implemented

- **complete qwen3 inference:** prefill and token-by-token decode, deterministic
  greedy sampling, byte-level bpe tokenization, text-only chat templates, and
  incremental utf-8 decoding.
- **validated checkpoint loading:** configuration, safetensors metadata, tensor
  inventory, shapes, dtypes, offsets, and tied output heads are checked. accepts
  a single weight file or an index with validated local shards.
- **cpu backends:** scalar reference kernels, exact-order threaded kernels, and
  optimized accumulator-lane/token-tiled kernels using a persistent worker pool.
  `auto` keeps the conservative threaded path on multi-core systems.
- **vulkan backend:** gpu-resident weights, activations, and transactional kv
  cache; wgsl compute kernels, cooperative reductions, four-row projections,
  vectorized weight loads, reusable rotary factors, and sharded kv storage.
- **weight formats:** f32, lossless packed bf16, and experimental lossy q8/q4
  matrix weights. packed formats currently require vulkan.
- **optional speculation:** prompt/history n-gram proposals with batched greedy
  verification and accepted/proposed-token counters.
- **reusable engine/session api:** checked tensor views, independent cached
  sessions, transactional f32 kv visibility, reusable forward scratch buffers,
  and cooperative cancellation.
- **embedded chat tui:** local model/device launcher, streamed markdown-style
  replies, unicode editing, model switching, context management, and telemetry.
- **developer tooling:** raw completion cli, warmed cpu/gpu benchmarks,
  numerical-parity tools, shader differential tests, learning material, and
  architecture/performance documentation.

this is a correctness-first engineering project, not a claim of production
serving readiness or support for every qwen variant.

## requirements

- **rust 1.93.1 with cargo**, pinned by `rust-toolchain.toml`.
  install through [rustup](https://rustup.rs/).
- **git** to clone the repository.
- **windows:** visual studio c++ build tools and a windows sdk for native builds.
  a terminal such as windows terminal or a powershell terminal is needed for chat.
- **linux:** a native linker/c toolchain; cpu and software-vulkan development
  checks are documented in the project notes.
- **optional gpu:** a functioning vulkan-capable graphics driver. the locally
  measured gpu is an nvidia rtx 3050 laptop with 6 gb vram. radeon execution is
  implemented, but rx 6700s hardware correctness/performance is not yet verified.
- **model assets and memory:** roughly 1.5 gb of weight download for 0.6b or
  4.1 gb for 1.7b, plus tokenizer files, build output, and runtime allocations.
  host ram, kv cache, scratch, and driver allocations are additional.
- **python 3** only for the supplied checkpoint downloader/verifier and optional
  developer tools. the normal application does not need python or pip packages.

cpu-only builds do not need vulkan. cuda toolkit and vulkan sdk installation
are not required by this project. this is a vulkan/f32 compute implementation,
not a cuda or tensor-core backend.

## setup on your system

### let your coding ai handle setup

open this repository in a coding assistant with terminal access and tell it:

> read skill.md in this repository and set up infen on my machine. verify local
> generation, then give me the command to launch the chat tui.

the [ai setup skill](%53%4b%49%4c%4c.md) contains a self-contained workflow for
prerequisites, verified model downloads, cpu/vulkan configuration, tests, and
troubleshooting. if your assistant cannot access the repository, attach the
linked file and provide your checkout location. without terminal access, it can
guide you through the commands but cannot perform setup for you.

automatic skill discovery depends on the assistant, so explicitly ask it to read
the file. it should ask before installing system prerequisites or changing
persistent environment settings. prefer manual setup? follow the steps below.

### 1. clone and verify rust

```sh
git clone https://github.com/adity82much/infen.git
cd infen
rustup show
cargo --version
```

rustup selects the pinned toolchain from the repository. cargo downloads crates
from the lockfile during the first build; use `--locked` to retain those versions.

### 2. download the default 0.6b checkpoint

from the project root:

```sh
python tools/reference/download_checkpoint.py --manifest tools/reference/checkpoint-manifest.json
```

on linux, use `python3` if that is your interpreter command.
**keep the `--manifest` option for 0.6b:** the python downloader defaults to the
separate 1.7b experiment when no manifest is given.

the downloader uses only python's standard library, resumes partial transfers,
checks pinned file sizes and hashes, and writes a verification receipt.
assets go into `checkpoints/` and are excluded from git. the default 0.6b revision
is `c1899de289a04d12100db370d81485cdf75e47ca`.

verify an existing download without fetching again:

```sh
python tools/reference/download_checkpoint.py --manifest tools/reference/checkpoint-manifest.json --verify-only
```

on linux, the original `bash tools/reference/download_checkpoint.sh` workflow is
also available; it additionally uses curl and jq. see the [reference tools][reference].

### 3. build and launch cpu chat

```sh
cargo build --locked --release --bin infen
cargo run --locked --release --bin infen -- --model 0.6b --cpu optimized --threads 4 --context 2048 --max-new-tokens 256
```

model short names are case-insensitive and resolve against discovered local
checkpoints. adjust the worker count to your cpu.

to open the model/device launcher instead:

```sh
cargo run --locked --release --bin infen
```

after building, the executable is `target/release/infen.exe` on windows or
`target/release/infen` on linux. running it directly does not invoke cargo.
`infen chat --model 0.6b` is the explicit chat command once it is on your path.

### 4. enable gpu execution

```sh
cargo build --locked --release --features vulkan --bins -j 2
cargo run --locked --release --features vulkan --bin infen -- devices
cargo run --locked --release --features vulkan --bin infen -- --model 0.6b --device vulkan --vulkan-adapter 0 --weights bf16 --context 2048 --max-new-tokens 256
```

**replace adapter `0` with the exact hardware index printed by `devices`.**
do not assume the integrated gpu is the discrete gpu.
production selection rejects cpu/software adapters unless software execution is
explicitly requested for correctness testing.

windows users with the measured rtx 3050 can use the helper after building:

```powershell
powershell -noprofile -executionpolicy bypass -file .\tools\run-gpu.ps1
```

the helper finds the rtx 3050 and uses bf16 weights. on another vulkan gpu,
pass `-adapter` with your index. its default chat budget is context 2048 and
256 new tokens. the execution-policy flag affects only this powershell process.

### 5. optional: install the windows launcher

```powershell
powershell -noprofile -executionpolicy bypass -file .\tools\install.ps1
```

open a new powershell window and type:

```sh
infen
```

the installer builds the gpu-enabled executable, copies it into your local
app-data programs directory, adds that location to your **user path**, and sets
the **infen_home** user environment variable to this project directory so local
checkpoints can be discovered. no administrator rights are needed.
re-run the installer after rebuilding; keep the project/checkpoints folder in place.
skip this step if you do not want user environment changes.

## full-screen chat tui

the launcher lets you choose a discovered model and a cpu/gpu device before
entering chat. gpu selection uses packed bf16; cpu selection uses optimized kernels.

- streamed replies render headings, bullets, bold text, and code.
- a live tokens-per-second readout and end-of-reply speed/length show progress.
- **f1** opens help; **f2** or `/panel` toggles the telemetry panel.
- **f3** or `/bg` toggles the dimmed public-domain school of athens backdrop.
- `/model` opens model selection; `/model 1.7b` switches directly. the old model
  is unloaded first, the visible conversation stays, and the next reply
  reprocesses it with the new model.
- **enter** sends; **alt+enter** or **ctrl+j** adds a newline.
  bracketed paste accepts multiline text without automatically sending it.
- **left/right**, **home/end**, **backspace/delete** edit unicode text.
  **ctrl+u** clears the draft; **pageup/pagedown** scroll the transcript.
  **tab** completes a slash command or inserts an example.
- **esc** cancels a reply. **ctrl+c** cancels generation or quits when idle.
  `/quit` exits even during loading/inference.
- `/new` or `/clear` resets the conversation without reloading weights.
  `/help` lists controls.

chat uses qwen3's non-thinking text template and a helpful system instruction.
override it with `--system "your instruction"`. there is no tool execution,
background daemon, remote inference service, or saved conversation history.

the tui runs inference on a worker thread. cancellation is cooperative between
prefill chunks and generated-token steps; a currently executing cpu/gpu operation
cannot be interrupted. terminal state is restored on normal exit and reported errors.
an interactive terminal is required; use raw generation for scripts and pipes.

## context and session behavior

engine/session allocations are retained, but each chat turn resets logical kv
visibility and prefills the retained formatted conversation again. cross-turn
prefix-cache reuse is not implemented.

the current direct chat defaults are context **4096** and up to **1024** reply
tokens; raw generation defaults are context **2048** and **32** new tokens.
the windows gpu helper deliberately uses smaller chat defaults of **2048/256**.
the setup examples set budgets explicitly, especially for 1.7b on a 6 gb gpu.

chat reserves the reply budget inside the context window and drops complete
oldest exchanges when needed, keeping the system instruction and displayed
transcript. the status reports dropped turns. an oversized newest message is
rejected and restored for editing; shorten it, increase context, or lower the
reply budget.

## raw completion cli

```sh
cargo run --locked --release --bin infen -- generate --model 0.6b --prompt "the capital of france is" --context 512 --max-new-tokens 32 --sampling greedy --timings
```

raw generation does not add the chat template. generated text goes to stdout;
load, stop, and timing diagnostics go to stderr.

| option | purpose |
| --- | --- |
| `--model 0.6b` / `--model 1.7b` | discover a downloaded model, or supply a directory |
| `--cpu auto` | conservative default cpu dispatch |
| `--cpu scalar` | scalar correctness reference |
| `--cpu threaded` | persistent workers preserving scalar reduction order |
| `--cpu optimized` | accumulator-lane and token-tiled kernels |
| `--threads 4` | choose persistent cpu worker count |
| `--device vulkan --vulkan-adapter 0` | select the exact gpu index |
| `--weights bf16` | exact packed checkpoint weights on vulkan |
| `--weights q8` / `--weights q4` | experimental lossy matrix storage on vulkan |
| `--speculative-ngram` | enable prompt/history proposals and batched verification |
| `--timings` | report timings and speculation counters; chat uses its status ui |

run `infen --help` for all options. only greedy sampling is implemented.

## weight formats and memory

explicit cli generation defaults to f32 storage. the launcher and windows gpu
helper select bf16 for hardware gpu chat.
cpu execution materializes bf16 checkpoint weights as f32. the vulkan bf16 path
can upload checkpoint bytes directly without a full f32 host copy.

| matrix format | estimated 0.6b resident weight payload | behavior |
| --- | ---: | --- |
| f32 | 2273.75 mib | baseline storage |
| bf16 | 1137.0 mib | preserves checkpoint weight values |
| q8 | 639.67 mib | lossy blockwise quantization |
| q4 | 355.48 mib | lossy blockwise quantization |

q8/q4 use one f32 scale per 32 weights. small normalization vectors stay f32.
these estimates exclude kv cache, activations, readbacks, alignment, driver
allocations, and loading temporaries. packed formats are rejected for cpu use.
smaller storage does not guarantee faster generation, and full-checkpoint q8/q4
quality has not been established.

## optional qwen3-1.7b

the original 0.6b remains the default. download the separately pinned 1.7b files:

```sh
python tools/reference/download_checkpoint.py
python tools/reference/download_checkpoint.py --verify-only
```

then, after building with vulkan:

```powershell
powershell -noprofile -executionpolicy bypass -file .\tools\run-gpu.ps1 -modelsize 1.7b -weights bf16 -context 2048 -maxnewtokens 128
```

or select it in the launcher. the pinned revision is
`70d244cc86ccca08cf5af4e1e306ecf908b1ad5e`.
the local 6 gb rtx 3050 has loaded and generated with bf16/context 2048.
that does not guarantee room for larger contexts or concurrent sessions.
the model has about 3282 mib of resident bf16/f32 weight payload and a 448 mib
f32 kv payload at context 2048, before other allocations.
see [1.7b validation and limitations](docs/qwen3-1.7b-results.md).

## benchmarks and recorded results

the warmed `infen_bench` harness reuses/reset sessions, reports the exact backend
and weight format, and separates setup/loading from measured inference.
its positional arguments are model directory, prompt, trials, backend, and
worker count for cpu or adapter index for vulkan:

```sh
cargo run --locked --release --bin infen_bench -- "<model-directory>" "the capital of france is" 5 optimized 4
cargo run --locked --release --features vulkan --bin infen_bench -- "<model-directory>" "the capital of france is" 5 vulkan 0 --weights bf16 --context 2048 --chunk 64 --max-new-tokens 64 --warmups 2
```

replace the quoted model-directory placeholder with your downloaded checkpoint
directory. benchmark options include `--cold-sessions`, `--speculative-ngram`,
`--context`, `--chunk`, `--max-new-tokens`, and `--warmups`.

for the windows helper:

```powershell
powershell -noprofile -executionpolicy bypass -file .\tools\run-gpu.ps1 -mode benchmark -trials 7 -warmups 2 -context 512 -maxnewtokens 64
```

the recorded 2026-11-01 rtx 3050 update used bf16, context 2048, chunk 64, a
25-token prompt, 64 new tokens, one warmup, three trials, and ac power:

| model | recorded decode throughput | recorded prefill |
| --- | ---: | ---: |
| qwen3-0.6b | 72.46 tokens/s | 123.5 ms |
| qwen3-1.7b | 34.84 tokens/s | 304.9 ms |

these are local measurements from the existing documentation, not universal
performance guarantees or new measurements from every installation.
see [rtx 3050 results](docs/rtx3050-optimization-results.md) for settings and
optimization history, and [cpu/vulkan results](docs/optimization-results.md)
for measured kernel and end-to-end comparisons.

speculation is workload-dependent and can regress. decode throughput counts
emitted tokens after the first token, including queued speculative results.
fixed-budget benchmark runs may continue after eos; they are not visible-chat
quality tests. power, thermals, background work, and caches affect results.
do not benchmark during builds or other gpu workloads.

historical raw logs and frozen executables remain local under ignored `target/`;
they are not distributed with this source repository. the authored result
documents preserve their methodology and summaries.

## tests and correctness checks

pre-publication verification passed **268 rust tests** across all targets and
features, plus **5 local downloader tests**. **21 opt-in rust tests** were ignored;
this regular run does not claim new hardware or independent oracle validation.

```sh
cargo test --locked --all-targets
cargo test --locked --release --all-targets --all-features -j 2
python -m unittest discover -s tools/reference -p test_download_checkpoint.py
```

coverage includes loader rejection cases, scalar/optimized kernels, kv
transactions, tokenization, streaming utf-8, chat formatting/context trimming,
unicode editing, cancellation, model discovery, and small-terminal rendering.
real-checkpoint and hardware tests are opt-in rather than silently required.

after downloading 0.6b, run the pinned tokenizer corpus check:

```sh
cargo test --locked --release --features vulkan --test tokenizer_parity -- --ignored
```

for explicitly selected windows gpu differential/lifecycle tests, use your
hardware adapter index:

```powershell
$env:infen_test_vulkan_adapter = '0'
cargo test --locked --release --features vulkan --lib backend::vulkan::qwen::tests -- --ignored --test-threads=1 --nocapture
remove-item env:infen_test_vulkan_adapter
```

with the variable unset, those ignored tests expect a software vulkan adapter.
software tests should run serially:

```sh
cargo test --locked --features vulkan backend::vulkan -- --ignored --test-threads=1
```

the linux-only `tools/chat_smoke.py` checks real-checkpoint multi-turn replies,
multiline paste, cancellation, resize, reset, and terminal restoration through a
pty. it accepts executable and checkpoint-directory arguments; captures go into
`target/chat-smoke-*`.

independent full-checkpoint numerical parity additionally requires the pinned
python oracle exporter and `checkpoint_parity` runner described in the
[reference tools][reference]. the oracle environment is optional and separate
from application dependencies; internal scalar comparisons are not independent
pytorch parity evidence.

## limitations and troubleshooting

- **missing models:** weights are not included in git. download the pinned
  checkpoint and check its receipt. short names search local checkpoints, the
  executable's ancestors, the working directory, and the configured home.
- **windows build/link errors:** install visual studio c++ build tools and a
  windows sdk, then reopen your terminal.
- **no vulkan devices:** build with `--features vulkan`, check the graphics driver,
  and inspect `infen devices`; cpu-only builds do not expose gpu execution.
- **wrong gpu:** pass the exact discrete adapter index. software lavapipe requires
  explicit `--allow-software-vulkan` and is not hardware performance evidence.
- **out of memory:** try 0.6b, bf16 on vulkan, a smaller context/reply budget, or cpu.
  resident weight size alone is not total memory use.
- **chat in a pipe:** use `generate` instead; chat needs an interactive terminal.
- **slow model loading:** loading includes validation, conversion/upload, and
  pipeline creation. warm os caches and direct bf16 upload change load times.
- **model quality:** small models can be wrong. q8/q4 can change tokens, only greedy
  sampling exists, and no broad quality evaluation is claimed.
- **architecture scope:** untied output heads and arbitrary qwen variants are not
  established support. there is no cross-turn prefix reuse, serving api, tool
  execution, or persistent chat history.

## project map and documentation

| path | purpose |
| --- | --- |
| `src/loader/`, `src/config.rs` | checkpoint validation and model configuration |
| `src/model/`, `src/kernel/` | qwen3 forward pass and cpu kernels |
| `src/backend/vulkan/` | gpu resources, execution, and wgsl shaders |
| `src/session.rs`, `src/cache.rs`, `src/scratch.rs` | generation state, kv transactions, and reusable storage |
| `src/tokenizer/`, `src/sampler.rs` | bpe, text/chat decoding, and greedy selection |
| `src/bin/infen.rs`, `src/bin/infen/` | cli, launcher, and full-screen chat |
| `src/bin/infen_bench.rs`, `tests/`, `tools/` | benchmarks, tests, setup, and reference tooling |
| `docs/`, `report/` | design notes, learning material, measurements, and authored report |

- [windows setup][windows]: launch tasks, driver/build requirements, and gpu checks.
- [learning roadmap][resources]: curriculum, scope, milestone gates, and resources.
- [engineering handbook][design]: system design, rust structure, memory/state,
  implementation planning, and solid principles.
- [architecture decisions][adr]: package, cache, and checkpoint-reference decisions.
- [chat implementation](docs/chat-implementation.md): tui behavior and validation.
- [cpu implementation plan](docs/design/07-cpu-inference-performance-plan.md).
- [radeon implementation status](docs/radeon-inference-plan.md).
- [future work][future]: remaining engineering and optimization directions.
- [research report][report]: authored report source, bibliography, and reading index.

model files are external and keep their upstream licenses. source publication
does not relicense model weights or third-party dependencies. no standalone
license for this project's own code is currently declared.

[windows]: %57%49%4e%44%4f%57%53-%53%45%54%55%50.md
[reference]: tools/reference/%52%45%41%44%4d%45.md
[resources]: docs/resources/%52%45%41%44%4d%45.md
[design]: docs/design/%52%45%41%44%4d%45.md
[adr]: docs/adr/%52%45%41%44%4d%45.md
[report]: report/%52%45%41%44%4d%45.md
[future]: docs/%46uture_work.md
