# Staged repository architecture

“Industry standard” here means explicit boundaries, tests, observability, and
controlled unsafe code—not a large number of crates on day one. Start as a
single library plus a thin CLI. Extract crates only when boundaries are stable.

The [engineering design handbook](../design/README.md) expands this overview with
concrete ownership, module/import rules, SOLID guidance, and transactional cache
contracts. Its detailed layout adds construction and scratch modules; its future
workspace places session orchestration in `infen-runtime` to keep core dependencies
acyclic.

## Stage A — baseline layout

```text
infen/
├── Cargo.toml
├── rust-toolchain.toml
├── README.md
├── LICENSE
├── docs/
│   ├── resources/
│   ├── design/
│   └── adr/
├── src/
│   ├── lib.rs
│   ├── error.rs
│   ├── config.rs
│   ├── tensor.rs
│   ├── dtype.rs
│   ├── loader/
│   │   ├── mod.rs
│   │   └── safetensors.rs
│   ├── tokenizer/
│   │   ├── mod.rs
│   │   ├── bpe.rs
│   │   └── chat.rs
│   ├── kernel/
│   │   ├── mod.rs
│   │   └── scalar.rs
│   ├── model/
│   │   ├── mod.rs
│   │   └── qwen3.rs
│   ├── cache.rs
│   ├── sampler.rs
│   ├── session.rs
│   └── bin/
│       └── infen.rs
├── tests/
│   ├── fixtures/
│   ├── tokenizer_parity.rs
│   ├── loader_validation.rs
│   ├── kernel_parity.rs
│   ├── qwen3_parity.rs
│   └── generation.rs
├── benches/
│   ├── kernels.rs
│   └── inference.rs
└── tools/
    └── reference/
        ├── README.md
        ├── requirements.lock
        └── export_qwen3.py
```

The CLI parses arguments and presents errors. It does not own model logic. The
library must be directly usable by integration tests and future frontends.

## Module responsibilities

### `tensor` and `dtype`

Provide only what Qwen needs: immutable weight views, owned scratch/activation
buffers, shape/stride metadata, checked slicing, and explicit dtype conversion.
Do not build dynamic computation graphs, broadcasting machinery, or autograd.

Separate:

- `TensorView<'a>`: non-owning typed bytes plus validated layout;
- `Buffer<T>`: owned contiguous memory for activations/cache;
- semantic shape structs where they prevent argument-order mistakes.

The scalar implementation may use ordinary slices directly. A tensor wrapper is
valuable only when it makes layout and validation clearer.

### `loader`

Maps or reads the file, validates its untrusted metadata, and exposes named weight
views. Model-specific code resolves Qwen tensor names and shapes; engine
construction coordinates the two and publishes a model only after validation.
The loader does not reorder weights silently. An explicit later packing step
belongs to a backend.

### `tokenizer`

Owns text/token conversion and special-token semantics. Chat formatting remains
separate from core BPE so each can be tested independently.

### `kernel`

Defines a small operation surface based on actual call sites. The scalar module
is permanently retained as the correctness reference. CPU SIMD paths use runtime
dispatch behind safe wrappers. Model orchestration must not contain AVX intrinsics.

Avoid a single enormous `Backend` trait with dozens of unrelated methods. Begin
with free functions or focused traits and generalize only when CUDA introduces a
real second storage/execution model.

### `model::qwen3`

Owns Qwen-specific weight structure, dimension checks, layer sequencing, and
tensor-name mapping. It calls kernels but does not know x86 intrinsics, CUDA
streams, file formats, tokenization, or CLI flags.

### `cache`

Owns KV capacity, positions, layouts, reset/truncate behavior, and overflow
checks. Cache mutation should be transactional at the token level: an error must
not leave the logical length inconsistent with stored keys/values.

### `sampler`

Transforms logits into a token choice. Greedy mode has no RNG. Stochastic modes
accept an explicit seeded RNG; this keeps model execution deterministic and
sampling testable.

### `session`

Coordinates tokenizer, model prefill/decode, cache, sampler, and stop conditions.
It is the eventual public API; it does not become an HTTP server.

## Stage B — optimized CPU layout

When scalar correctness is stable, add:

```text
src/kernel/
├── scalar.rs
└── cpu/
    ├── mod.rs          # runtime dispatch and safe public entry points
    ├── portable.rs     # compiler-vectorizable loops
    ├── avx2.rs         # unsafe implementation, small surface
    ├── avx512.rs       # optional, never assumed globally
    ├── packing.rs      # backend-specific packed weights
    └── thread_pool.rs
```

Each unsafe function must document:

- CPU feature required;
- pointer validity, alignment, and initialized-length requirements;
- aliasing rules;
- bounds/multiple/tail assumptions;
- why the safe wrapper enforces them.

Keep scalar tails unless a masked vector tail is measurably better. Test lengths
around vector and tile boundaries.

## Stage C — workspace extraction

Extract a Cargo workspace only after the baseline API stops changing frequently:

```text
crates/
├── infen-core/          # foundational config, errors, dtype, shape types
├── infen-format/        # safetensors; GGUF later
├── infen-tokenizer/     # Qwen-compatible BPE and chat template
├── infen-model-qwen3/   # Qwen orchestration and weights
├── infen-cpu/           # scalar, threaded, SIMD, quantized kernels
├── infen-runtime/       # engine construction and session orchestration
└── infen-cli/           # thin binary
```

Do not make a crate for every module. Crates are compilation and dependency
boundaries, not folders with a stronger name.

## Stage D — GPU backends

Add GPU code after the CPU model contract is stable:

```text
crates/
├── infen-device/        # device IDs, capabilities, storage/copy contracts
├── infen-cuda/          # CUDA context, buffers, streams, kernels, cuBLAS baseline
└── infen-vulkan/        # optional later consumer AMD path
```

Device tensors must carry device identity. Operations across devices require an
explicit transfer or collective; never hide a PCIe copy behind an innocent
`as_slice`-style method.

## Dependency direction

```text
CLI -> runtime -> Qwen model -> operation contracts <- CPU/CUDA backend
          |                                         ^
          +-----------------------------------------+
          +-> formats
          +-> tokenizer

Shared foundational types sit below these components, never above runtime.
```

Formats do not depend on the model. Kernels do not depend on tokenization. The
CPU backend does not depend on CUDA. Python reference tools never become a Rust
runtime dependency.

## API rules worth deciding early

- Config dimensions use validated newtypes or checked `usize` conversion.
- Public APIs return typed errors; CLI adds context and exit codes.
- Tensor shape strings appear in all mismatch errors.
- Model/load/session construction is fallible; kernel hot paths avoid repeated
  validation only behind validated types.
- Dtypes, layouts, and devices are explicit enums, not strings after parsing.
- Generation accepts cancellation later, but async is not required internally.
- Logging/tracing is outside numeric inner loops.

## Design records

Create short architecture decision records under `docs/adr/` for choices that
are expensive to reverse:

- target checkpoint and pinned revision;
- tensor/weight layout;
- tokenizer implementation contract;
- KV cache layout;
- CPU dispatch strategy;
- quantization format;
- CUDA binding/compilation strategy;
- multi-GPU partitioning.

An ADR states context, decision, alternatives, consequences, and evidence. It is
not a diary of every coding decision.

## CI quality gates

Run on every change:

```text
cargo fmt --all --check
cargo clippy --workspace --all-targets --all-features -- -D warnings
cargo test --workspace --all-features
cargo doc --workspace --no-deps
```

Use separate jobs for sanitizer/Miri-compatible code, Python fixture validation,
AVX2-capable hardware, and long model tests. Do not use noisy shared CI timing as
a hard performance-regression gate; run controlled benchmarks on named machines.
