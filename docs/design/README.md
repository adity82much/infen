# Engineering design handbook

This handbook translates the [learning roadmap](../resources/README.md) into a
proposed implementation design. It assumes Java experience and beginner Rust.
It specifies the first CPU release in detail and describes extension boundaries
for later phases; GPU and serving interfaces remain proposals until tested.

All source trees, signatures, commands, and examples here describe future work.
They are not evidence of a working engine. Rust snippets marked `rust,ignore`
illustrate a contract and may omit surrounding types or implementations.

## Reading order

1. [System design](01-system-design.md): components, data flow, math, memory,
   failure handling, and future execution backends.
2. [Files and module boundaries](02-project-structure.md): the proposed file tree,
   responsibilities, imports, Cargo setup, and eventual workspace extraction.
3. [Rust for this engine](03-rust-engineering.md): ownership, borrowing, lifetimes,
   types, errors, traits, concurrency, unsafe code, and practical exercises.
4. [SOLID in Rust](04-solid.md): each principle applied to real engine boundaries,
   including when free functions and enums are preferable to traits.
5. [API and state contracts](05-api-and-state.md): construction, generation,
   transactional KV writes, sampling, layouts, and error semantics.
6. [Implementation and verification](06-implementation-plan.md): ordered vertical
   slices, acceptance checks, tooling, and operational behavior.

The existing [repository architecture](../resources/04-repository-architecture.md)
remains the staged overview. This handbook refines its module responsibilities:
generic file parsing belongs to `loader`, Qwen tensor-name mapping to
`model::weights`, and construction across both to `engine`. At workspace
extraction, session orchestration belongs to a separate runtime crate so that a
shared core crate never depends back on model or backend implementations.

## Design commitments

| Build first | Add when justified | Defer |
|---|---|---|
| One package, library and CLI | Workspace with stable dependency boundaries | Crate per module |
| Concrete CPU types and free kernels | Focused operation contracts | Universal tensor/backend framework |
| f32 arithmetic, owned converted weights | Packed/quantized weights, device storage | Autograd and training |
| One request, explicit cache capacity | Multiple independent sessions | HTTP scheduling and paged caches |
| Scalar parity and greedy sampling | SIMD, threads, stochastic sampling | Performance promises without measurements |

SOLID guides responsibility and substitution. It does not require inheritance,
an interface for every struct, or a dependency-injection framework.

## Sources and reproducibility

Official Rust, Cargo, safetensors, and Qwen documentation is linked near the
relevant design. References were checked on 2026-09-07. Upstream `main` and
`latest` links are explanatory references, not reproducibility pins. Before
creating fixtures, record exact checkpoint revision, file hashes, Rust toolchain,
dependency lockfiles, Python environment, tokenizer assets, and numerical mode.
No immutable model revision has been selected by this design.
