---
name: infen-setup
description: >-
  Set up, build, verify, and launch the infen Rust Qwen3 inference engine without
  reading the README. Use when the user asks to install infen, get its chat TUI
  running, download its models, configure CPU or Vulkan execution, or troubleshoot
  initial setup. This is the Rust LLM engine, not the separate asr-infen speech
  recognition project.
compatibility: Requires filesystem and shell access, git, rustup/cargo, a native linker, and Python 3 for checkpoint downloads. GPU mode additionally requires a Vulkan-capable driver.
---

# infen setup

## purpose

take the user from a checkout to verified local text generation and a ready-to-run
full-screen chat tui. this file is self-contained; do not read the readme as a
prerequisite. use the current manifests, scripts, and cli help if implementation
details differ from these instructions.

this is plain markdown with skill metadata, not a provider-specific api. any
coding assistant with shell access can follow it. automatic discovery depends
on the assistant; otherwise the user can say:

> read SKILL.md and set up infen on this machine. verify generation, then give
> me the command to open chat.

## safety and scope

- work only in the rust project whose `Cargo.toml` package name is `infen`.
  do not confuse it with `asr-infen`, install whisper, or modify a sibling project.
- preserve existing files, checkpoints, user changes, and the dependency lockfile.
  do not delete corrupt assets automatically: the downloader deliberately preserves
  them so a mismatch can be investigated.
- describe downloads and approximate size before starting: 0.6b weights are about
  1.5 gb; optional 1.7b assets are about 4.1 gb. build dependencies need additional
  space and network access. respect offline requests and download limits.
- ask before installing system prerequisites, changing drivers, using administrator
  privileges, or changing persistent environment variables. prefer existing tools.
- do not change global execution policy, disable security checks, upload model
  assets, publish repositories, or install optional oracle/pytorch packages.
- do not launch an interactive tui through a headless tool. verify with `generate`,
  then hand the user the interactive launch command unless a real terminal is available.
- report only observed results. successful builds and historical benchmark numbers
  do not prove gpu inference, chat quality, or independent numerical parity.

## 1. identify the checkout and environment

locate the checkout from the user's path or this file's parent directory. inspect
`Cargo.toml`, `rust-toolchain.toml`, and, if present, `git status --short`.
the package should be `infen`, with rust 1.93.1 currently pinned.

if there is no checkout, clone into a user-approved location:

```sh
git clone https://github.com/adity82much/infen.git
cd infen
```

the repository may be private. if access fails, ask the user to authenticate or
supply a checkout; do not request their token in chat.

detect the os, architecture, free disk/ram, logical cpu count, and available
commands. check:

```sh
rustup show
cargo --version
```

also check `python --version` on windows or `python3 --version` on linux. use that
working python 3 command in the later examples; there are no pip dependencies.
run commands from the project root. do not hardcode this author's home directory.

prerequisites:

| platform | required |
| --- | --- |
| windows | rustup/cargo, visual studio c++ build tools, windows sdk, git, python 3 for downloads |
| linux | rustup/cargo, native c/linker toolchain, git, python 3 for downloads |
| gpu mode | vulkan feature build and a functioning hardware vulkan driver |

rustup should honor the repository toolchain pin. if it is missing, explain that
`rustup toolchain install 1.93.1 --profile minimal --component rustfmt --component clippy`
downloads the pinned toolchain before running it. do not change the global default.
reopen the terminal after external tool installation when needed.

cpu mode needs no gpu. cuda toolkit, vulkan sdk, ollama, and python machine-learning
packages are not application requirements. macos/metal setup is not validated;
do not promise it works or invent a metal backend.

## 2. choose a conservative configuration

use qwen3-0.6b by default. keep 1.7b opt-in.
honor an explicit cpu/gpu request. otherwise establish the cpu baseline first;
offer vulkan if a suitable driver/device is available.

- cpu: `--cpu optimized`, with a worker count no larger than the detected logical
  cpu count. four workers is a reasonable starting point where available.
- gpu: `--device vulkan --weights bf16`, with the exact adapter index discovered
  below. q8/q4 are experimental lossy formats, not setup defaults.
- initial generation check: context 512, at most 16 new tokens.
- initial chat: context 2048, 256 new tokens for 0.6b; 128 new tokens for 1.7b.
  explicit budgets avoid larger direct-chat defaults on memory-limited hardware.
- disable speculation for initial verification.

vulkan is not cuda/tensor-core execution. rtx 3050 6 gb has recorded hardware
validation; radeon support is implemented but rx 6700s hardware results remain
unverified. do not infer compatibility or performance from a gpu brand alone.

## 3. obtain or verify model assets

use the manifest explicitly for the default 0.6b model:

```sh
python tools/reference/download_checkpoint.py --manifest tools/reference/checkpoint-manifest.json
```

on linux replace `python` with `python3` if necessary.
**omitting `--manifest` downloads 1.7b, not 0.6b.**

for an existing completed 0.6b checkpoint, verify instead:

```sh
python tools/reference/download_checkpoint.py --manifest tools/reference/checkpoint-manifest.json --verify-only
```

the standard-library downloader checks file sizes and pinned sha256/git hashes,
resumes `.partial` files, and writes `infen-verified-assets.json`. it preserves
mismatched final files. do not bypass verification or replace the pinned revision.
if verification fails, report the exact path and error before proposing a repair.

the default layout is `checkpoints/<model-name>/<revision>/`. let the script
preserve the exact case from the manifest, especially on linux. cli short names
`--model 0.6b` and `--model 1.7b` resolve case-insensitively against discovered
models. for assets elsewhere, the downloader accepts `--directory`; pass that
actual directory as `--model` rather than assuming short-name discovery will find it.

only when the user chooses 1.7b:

```sh
python tools/reference/download_checkpoint.py --manifest tools/reference/qwen3-1.7b-manifest.json
```

to verify it, append `--verify-only` to the same command.
check `checkpoints/` remains ignored by git.

## 4. build and verify

### cpu baseline

```sh
cargo build --locked --release --bin infen
cargo test --locked --all-targets
cargo run --locked --release --bin infen -- generate --model 0.6b --cpu optimized --threads 4 --prompt "the capital of france is" --context 512 --max-new-tokens 16 --sampling greedy --timings
```

replace the worker count with the value chosen above. use the matching model
short name or explicit directory if the user chose another asset location.
prefer running the already built executable directly for repeated smoke checks.

success requires exit code zero, a selected cpu backend, emitted text, and a
normal stop reason. inspect stdout and stderr: diagnostics on stderr are expected
and do not alone indicate failure. an answer need not match a fixed sentence.

### vulkan

```sh
cargo build --locked --release --features vulkan --bins -j 2
cargo run --locked --release --features vulkan --bin infen -- devices
```

record the exact hardware adapter index/name. replace `0` below with that index:

```sh
cargo run --locked --release --features vulkan --bin infen -- generate --model 0.6b --device vulkan --vulkan-adapter 0 --weights bf16 --prompt "the capital of france is" --context 512 --max-new-tokens 16 --sampling greedy --timings
cargo test --locked --release --all-targets --all-features -j 2
```

success requires actual generation with the requested hardware backend reported
in diagnostics, not just device enumeration. leave ignored tests ignored for
routine setup: some require software adapters, external fixtures, or explicit
hardware selection. do not blanket-run every ignored gpu test.

do not run benchmarks alongside builds or other gpu work. the engine requires
neither downloaded models nor a gpu for most regular unit tests.

## 5. give the user the tui launch command

after a release build, the executable is:

- windows: `.\target\release\infen.exe`
- linux: `./target/release/infen`

running it with no arguments opens the model/device launcher. it discovers local
models and offers optimized cpu or bf16 gpu choices available in that build.

for a controlled first chat, provide the applicable explicit command:

```powershell
.\target\release\infen.exe chat --model 0.6b --cpu optimized --threads 4 --context 2048 --max-new-tokens 256
.\target\release\infen.exe chat --model 0.6b --device vulkan --vulkan-adapter 0 --weights bf16 --context 2048 --max-new-tokens 256
```

on linux use `./target/release/infen` and the same arguments.
substitute the selected model, worker count, and adapter; use 128 new tokens for
the initial 1.7b chat. present only the chosen command, not both unexplained alternatives.

quick controls: enter sends; alt+enter adds a newline; esc cancels; ctrl+c
cancels generation or exits when idle. `/new` clears chat, `/model` switches
downloaded models, `/quit` exits. f1 shows help, f2 toggles telemetry, and f3
toggles the painting backdrop. conversations are in memory, not persisted.

### optional windows installation

only if the user wants to type `infen` from any terminal, explain and request
approval for the installer's user-path and `INFEN_HOME` changes, then run:

```powershell
powershell -noprofile -executionpolicy bypass -file .\tools\install.ps1
```

this builds/copies the vulkan-enabled executable to the user's local programs
directory and records the current project location for model discovery. the
policy bypass is process-local. no administrator rights are required. after
installation, open a new terminal and type `infen`; re-install after rebuilding.
do not run the installer for users who only want cpu/local-folder execution.

## targeted recovery

| symptom | action |
| --- | --- |
| private clone denied | ask for repository authentication or an existing checkout |
| missing linker/windows sdk | identify the missing prerequisite and ask before installing |
| download interrupted | rerun the same explicit-manifest command; retain partial files |
| hash mismatch | report the affected file; do not silently remove it or weaken checks |
| model not discovered | inspect the downloader destination and pass its exact path |
| gpu support unavailable | rebuild with `--features vulkan`; confirm the driver |
| wrong adapter or software only | inspect `devices`; choose hardware or offer cpu, not fake gpu success |
| out of memory | close competing work, use 0.6b/bf16, reduce context, or offer cpu |
| tui rejects redirected input | verify with `generate`; have the user open chat in a real terminal |
| executable not found outside checkout | use its explicit path or discuss optional installation |

if a command fails, stop dependent steps and diagnose that failure. inspect the
specific script, manifest, or `--help` as needed rather than reading every document.
do not rewrite engine code to hide an environment/setup problem.

## completion report

return a short summary containing:

1. project location and selected model/backend, including the actual gpu identity.
2. download verification, build, generation, and test results actually observed;
   distinguish skipped checks and unresolved blockers.
3. one copy-paste command to start the tui with the verified settings.
4. any persistent system/user changes made with approval.

if tools are unavailable, provide the relevant commands and clearly say setup was
not executed. never label an unexecuted plan as a successful installation.
