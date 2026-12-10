# Running Infen on Windows / RTX 3050

Open this folder (the one containing `Cargo.toml`) in VS Code.

## Easy launch

1. Close all VS Code windows and reopen the folder after Rust installation.
2. Select **Terminal > Run Task**.
3. Select **Infen: Chat on RTX 3050**.

The task first builds the GPU-enabled release executable, then selects the
RTX 3050 and starts chat using packed BF16 weights. Enter sends a message;
`/quit` exits. Plug in the laptop for consistent performance.

For performance measurements, select **Infen: Benchmark RTX 3050** instead.
Compare `decode_p50_tok_s` (higher is faster) and `prefill_p50_ms` (lower is
faster) using the same prompt and settings. These benchmarks are measurements,
not a guarantee that GPU execution outperforms CPU execution.

## Terminal commands

From this folder in PowerShell:

```powershell
cargo build --locked --release --features vulkan --bins -j 2
powershell -NoProfile -ExecutionPolicy Bypass -File .\tools\run-gpu.ps1
```

Benchmark or run a non-interactive generation check:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\tools\run-gpu.ps1 -Mode Benchmark
powershell -NoProfile -ExecutionPolicy Bypass -File .\tools\run-gpu.ps1 -Mode Generate
```

The execution-policy option applies only to that PowerShell process. It does not
change your Windows execution-policy settings.

List adapters:

```powershell
.\target\release\infen.exe devices
```

The launcher also accepts `-Adapter N`, `-Model DIRECTORY`, `-ModelSize 0.6B|1.7B`, `-Prompt TEXT`,
`-Context N`, `-MaxNewTokens N`, `-Trials N`, `-Warmups N`,
`-SpeculativeNgram`, and `-Weights f32|bf16|q8|q4`. Context and token defaults
remain mode-specific; `0` selects those defaults. Q8 and Q4 are experimental lossy formats; they can
change model output. BF16 preserves checkpoint weights but does not guarantee
faster execution. All formats still use the project's Vulkan compute kernels;
this is not a CUDA or Tensor Core implementation.

RTX 3050 hardware measurements and validation are recorded in
[`docs/rtx3050-optimization-results.md`](docs/rtx3050-optimization-results.md).

## Optional Qwen3-1.7B experiment

The original **0.6B remains the default**. To download the separate official
1.7B checkpoint (about 4.1GB, pinned revision, verified hashes), use Python's
standard-library downloader:

```powershell
python .\tools\reference\download_checkpoint.py
cargo build --locked --release --features vulkan --bins -j 2
powershell -NoProfile -ExecutionPolicy Bypass -File .\tools\run-gpu.ps1 -ModelSize 1.7B -Weights bf16 -Context 2048 -MaxNewTokens 128
```

If interrupted, rerun the download command; `.partial` files resume and completed
files are verified. No account or extra Python package is needed. Keep the
laptop connected to power; initially leave speculation disabled.

The loader now accepts either `model.safetensors` or
`model.safetensors.index.json` with its local shard files. Single-file weights
take precedence if both exist. The complete index, file inventories, byte ranges,
BF16 tensor shapes and optional tied output head are validated before execution.
This does not add untied output-head support or support every Qwen variant.

For a first non-interactive check, add `-Mode Generate -Prompt 'The capital of France is'`.
Local 1.7B hardware results, when available, are recorded separately in
`docs/qwen3-1.7b-results.md`; do not reuse the 0.6B throughput figures as a 1.7B claim.

## Dependencies

- Rust **1.93.1**, with Cargo, rustfmt, and Clippy; pinned in `rust-toolchain.toml`.
- Visual Studio C++ build tools and Windows SDK for native Windows compilation.
- NVIDIA's Vulkan-capable graphics driver.
- Rust crates in `Cargo.lock`, installed automatically by Cargo. `--locked`
  preserves the existing dependency versions.
- Qwen3-0.6B checkpoint at the exact revision in
  `tools/reference/checkpoint-manifest.json`. The ZIP omitted these model assets.
- VS Code's **rust-analyzer** extension for Rust editing support.

The existing `target/` logs and historical Linux executables were preserved.
Windows executables are built separately as `target/release/*.exe`.

CUDA Toolkit, Vulkan SDK, Python packages, an API server, and an account are
**not needed to build or run the Rust engine**. Python is used to verify the
downloaded checkpoint; that verifier uses only the Python standard library.

`tools/reference/requirements.lock` describes a separate, optional Linux Python
reference environment used to export numerical correctness fixtures. It is not
an application dependency list and should not be installed globally to run this
Windows app. The terminal smoke-test script is also Linux-specific.

## Tests

```powershell
cargo test --locked --release --all-targets --all-features -j 2
cargo test --locked --release --features vulkan --test tokenizer_parity -- --ignored
```

The ignored software-Vulkan tests require a separate software adapter; they
are not RTX 3050 performance tests. Full numerical checkpoint parity additionally
requires independently exported Python oracle files.

To explicitly run the ten Qwen shader differential/lifecycle tests on your
hardware instead of a software adapter (use the index printed by `devices`):

```powershell
$env:INFEN_TEST_VULKAN_ADAPTER = '0'
cargo test --locked --release --features vulkan --lib backend::vulkan::qwen::tests -- --ignored --test-threads=1 --nocapture
Remove-Item Env:INFEN_TEST_VULKAN_ADAPTER
```

This variable affects only the Qwen unit-test adapter helper. With it unset,
those ignored tests retain their original software-adapter requirement. It does
not change production adapter selection or the separate software GEMV test.
