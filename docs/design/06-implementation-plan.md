# Implementation and verification plan

Build in vertical slices with evidence at each boundary. These refine the
[roadmap phases](../resources/01-roadmap.md), rather than replacing their learning
gates. The table is the source of truth for the remaining order; early runtime
foundations are now present in `src/` and continue to be built vertically.

## Ordered implementation slices

| Slice | Main files | Deliverable and completion evidence |
|---|---|---|
| 1. Package and numeric types | `Cargo.toml`, `lib.rs`, `error.rs`, `tensor.rs` | Checked matrix view, tiny dot/GEMV; build, docs, tests clean |
| 2. Reference provenance | `tools/reference/`, `tests/fixtures/` | Pinned assets/environment; independently exported tiny numerical fixtures |
| 3. Scalar primitives | `kernel/scalar.rs` | GEMM, RMSNorm, SiLU, RoPE, causal GQA; shape and numeric parity |
| 4. Metadata and weights | `config.rs`, `loader/`, `model/weights.rs` | Validated inventory and f32 materialization; malformed files rejected |
| 5. Tokens and chat | `tokenizer/` | Unicode/BPE/special token/template parity against pinned oracle |
| 6. One layer | `model/qwen3.rs`, `scratch.rs` | Every intermediate matches; `T=1`, `T=2`, short prompt |
| 7. Whole uncached model | `model/`, `engine.rs` | Final logits and 32-token greedy fixture suite match |
| 8. Cached generation | `cache.rs`, `session.rs`, `sampler.rs` | Cached/full-prefix agreement; failure/limit/reset tests |
| 9. Usable CLI | `bin/infen.rs`, output adapter | Local prompt -> text; actionable errors and separate stderr diagnostics |
| 10. Allocation and measurement | `benches/`, allocation test harness | Prepared decode allocates zero times; measured prefill/decode/memory |
| 11. CPU optimization | `kernel/cpu/` | Each change passes parity plus profiler and end-to-end evidence |
| 12. Future capabilities | Quantization/device/workspace files | New ADR, capability tests, quality and performance gates |

Slice 1 should remain small enough to read together. Do not begin by filling every
proposed file with `todo!()` or traits lacking implementations. Each slice leaves
something executable and independently testable.

## Reference artifacts

Every fixture manifest records model repository plus immutable revision, SHA-256
of all relevant assets, tokenizer/template configuration, exact library versions,
dtype and conversion policy, input IDs/positions, shapes/layouts, and tolerances.
Use tiny synthetic fixtures in ordinary CI and opt-in full-checkpoint fixtures
for integration. Resolve the real checkpoint revision before exporting anything;
a URL containing `main` is not a pin.

Save intermediate arrays with explicit dtype, shape, byte order, and names.
Choose `.npy` or a documented raw-binary format with JSON metadata. Keep the
reader small and validate fixture byte lengths just as carefully as model files.

For the baseline comparison, explicitly convert the reference model to f32 and
record attention implementation/precision settings. If comparing to BF16 reference
execution instead, treat it as a different tolerance suite; do not expect the
two numerical modes to have identical logits.

## Boundary-focused tests

| Boundary | Tests that catch meaningful failures |
|---|---|
| Dimensions | Overflow, zero dimensions, incorrect GQA divisibility, unsupported config semantics |
| File parser | Truncated prefix/header, oversized header, duplicate names, overlap, holes, invalid dtype/offset/byte count |
| Weights | Missing name, wrong shape, incompatible tied head, nonfinite converted weights |
| Tokens | Emoji, combining marks, whitespace, contractions, special-token boundaries, round-trip bytes |
| Kernels | Known answers, random tiny cases, uneven widths, non-vector tails, shape failure before mutation |
| Qwen layer | Checkpoints after each norm/projection/RoPE/attention/residual/MLP |
| Cache | Full-prefix parity at every position, one/multiple chunks, exact capacity, reset and truncate bounds |
| Failure | Inject failure after selected layers; committed prefix unchanged and retry equivalent to clean run |
| Sampler | Equal maxima, NaN/Inf policy, invalid temperature/top-p, top-p crossing candidate, seeded repeatability |
| Session | First-token off-by-one, pending token, EOS, zero output request, max tokens, context exhaustion |
| Output | UTF-8 fragments, stop ID suppression, sink failure after state advancement |

Some tiny configs used by fixtures differ in dimensions from the production
checkpoint while preserving supported Qwen semantics. Test constructors should
not silently bypass shape validation. Never use plausible generated prose as
the only model test.

## Allocation and memory verification

Preallocate the successful one-token model path, warm it up, then count allocations
around repeated `decode_one` calls in a dedicated isolated test process. Assert
the count is zero. Keep fixture reading, timing-result aggregation, and printing
outside the counted region; distinguish model-core, sampling, and output scopes.
Reserve token history and sampler workspace too before claiming the complete
generation loop is allocation-free.

Test memory-plan arithmetic without making giant allocations. Measure real RSS
at load, post-conversion, after prefill, and at maximum context. Test small
capacity failures deterministically rather than intentionally exhausting the host.

## CI and local checks

Once Rust source exists, ordinary CPU CI runs formatting, clippy, tests, and
documentation as listed in the [Cargo guide](02-project-structure.md). Add Rust
documentation examples that compile when APIs stabilize. Check Markdown relative
links in the documentation job.

Separate heavier suites:

- Full-model parity uses explicit local/downloaded pinned assets; an absent model
  is a reported skipped optional suite, not a passing model test.
- Miri-compatible tests cover pure safe/unsafe memory logic as applicable; mmap,
  native SIMD, and GPU execution need their own supported test environments.
- SIMD conformance runs on hardware supporting the selected path; scalar fallback
  is tested independently and unsupported forced paths fail clearly.
- CUDA builds/tests run only in a configured toolkit/device job once added.
- Controlled benchmarks run on named hardware with recorded power/thread settings.

The roadmap's initial `--all-features` check is appropriate only while all features
are compatible with the runner. When CUDA or other platform-dependent features
arrive, use an explicit feature/platform matrix; a CPU runner need not build every
optional backend. Do not suppress errors to make such a matrix appear green.

## Proposed CLI contract

These are future command shapes, not commands available in this repository:

```sh
infen inspect --model /path/to/checkpoint
infen generate --model /path/to/checkpoint --prompt "Explain a KV cache" \
  --context 512 --max-new-tokens 32 --sampling greedy
infen bench --model /path/to/checkpoint --prompt-tokens 128 \
  --decode-tokens 32 --cpu scalar
```

`inspect` reports supported config, validated tensor inventory, and memory estimate;
it must say whether inspection stopped before full f32 materialization.
`generate` writes text to stdout, diagnostics to stderr, and reports a stop reason
in optional machine-readable stats. `bench` records actual token lengths, model
hashes, build flags, CPU mode, and separate timing boundaries. Add chat input only
with an explicit supported template mode; raw completion and chat are distinct.

Missing assets, unsupported formats, invalid configuration, and unavailable forced
CPU features return a nonzero exit status with an actionable error. Broken output
pipes and cancellation end the output run cleanly according to a documented CLI
policy. The library never calls `process::exit`.

## Release acceptance

`v0.1-correct-cpu` requires a working local text-generation flow, not merely clean
unit tests. Run the frozen prompt suite through the official tokenizer/reference
and Infen; compare IDs, layer values, final logits, and cached decode. Exercise
prompt lengths 1, 2, 127, 512, and 2,048 subject to each configured capacity. Save
the manifest and result summary with the release.

State numerical tolerances before accepting changes, report the first divergent
intermediate when they fail, and distinguish low-margin greedy differences from
implementation errors. Do not silently relax tolerances until tests pass.

Before optimization, save scalar timings and memory figures on the named target
machines. Each optimized change needs a profile identifying the cost, kernel
before/after results, end-to-end before/after results, and unchanged correctness
gates. Consult [correctness and benchmarking](../resources/05-correctness-and-benchmarking.md)
for the full reporting protocol.
