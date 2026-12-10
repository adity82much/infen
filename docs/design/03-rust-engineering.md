# Rust engineering for this engine

This guide covers the Rust needed to implement the roadmap. It is a working
companion to the Rust Book, not an exhaustive language reference. Learn each
concept while building the associated engine component.

## Translate Java experience carefully

| Familiar concept | Rust tool | Engine consequence |
|---|---|---|
| Class with fields and methods | `struct` plus `impl` | Data ownership is explicit |
| Interface | Trait | Use for a real behavioral contract |
| Subclass hierarchy | Composition, enums, traits | Weights/cache are fields, not base classes |
| Garbage-collected reference | Owned value or checked borrow | A weight view cannot outlive its storage |
| Nullable result | `Option<T>` | Exhaustively handle absent state |
| Checked exception | `Result<T,E>` and `?` | Callers decide recovery and presentation |
| Array/list | `[T; N]`, slice, `Vec<T>` | Choose fixed size, borrowed region, or owner |
| Shared reference across threads | `Arc<T>` with suitable field types | Share immutable weights, isolate mutable sessions |
| Package namespace | Module; Cargo package/crate at larger scale | Files and dependency boundaries are different concepts |

Rust has no need for `AbstractModel`, `ModelFactoryFactory`, or getters/setters
around every private field. Put invariants in constructors and behavior in methods;
use plain free functions for operations like dot products.

## Ownership, moves, and allocation

`Vec<f32>` owns an allocation; moving that value transfers ownership of the
buffer handle rather than copying every element. `clone()` copies its elements
and allocates another buffer. For engine weights, an accidental clone can be a
large memory and latency regression. Treat clones in numeric code as review
points, not as a default solution to compiler errors.

Use `&[f32]` for a borrowed input region and `&mut [f32]` for an exclusive output
region. The compiler checks that safe references obey borrowing rules. A borrow
does not transfer ownership; the original allocation must remain valid while the
borrow is used. See [references and borrowing](https://doc.rust-lang.org/book/ch04-02-references-and-borrowing.html).

Proposed kernel signature:

```rust,ignore
pub(crate) fn gemv(
    weights: MatrixRef<'_>, // [out, in], row-major
    input: &[f32],        // [in]
    output: &mut [f32],   // [out], overwritten
) -> Result<()>;
```

The caller allocates output. Returning `Vec<f32>` from every primitive would
make allocation part of every layer. Separate an intentionally in-place operation
such as `scale_in_place(&mut [f32], scale)` from an out-of-place operation; the
signature and documentation should describe aliasing and overwrite behavior.

`Vec::with_capacity(n)` reserves space but has length zero. Initialize buffers
before safe indexed writes: a fallible preparation path can use `try_reserve_exact`
followed by `resize(n, 0.0)`. Do not use unsafe `set_len` to expose uninitialized
`f32` elements. Allocation estimates do not turn process-wide OOM into a fully
recoverable condition; keep budgets and operating-system headroom.

Use `Box<[f32]>` for a finalized weight allocation that never changes length.
Use `Vec<f32>` when construction or reusable workspace benefits from its capacity
API. A `Vec` guarantees alignment for its element type, not arbitrary SIMD
alignment. Use unaligned SIMD loads or an explicitly aligned allocator later.

## Borrow checker patterns that preserve the design

Prefer borrowing disjoint fields over borrowing an entire session through a
helper that returns a mutable view. A typical forward call can split the fields:

```rust,ignore
let Self { model, cache, scratch, logits, .. } = self;
model.decode_one(token, cache, scratch, logits)?;
```

For two non-overlapping regions of one buffer, use `split_at_mut`. Do not create
two arbitrary mutable slices from the same pointer merely because the compiler
rejects ordinary indexing. Prove the regions are disjoint through the safe API.

For residual connections, plan buffers explicitly: retain `x`, compute a branch
into `branch`, then add the branch into `x`. Reusing `x` for normalization before
preserving its residual changes the mathematics even if the code compiles.

Avoid `Rc<RefCell<_>>` or `Arc<Mutex<_>>` as a general borrow-checker workaround.
They introduce runtime borrowing/locking and can obscure who owns request state.
Use them only when actual shared mutation is required by the design.

## Lifetimes and borrowed views

A lifetime annotation relates references; it does not keep memory alive or
extend an allocation's lifetime. A view should borrow its backing storage:

```rust,ignore
pub(crate) struct MatrixRef<'a> {
    data: &'a [f32],
    rows: usize,
    cols: usize,
}

impl<'a> MatrixRef<'a> {
    // Validate checked rows*cols == data.len(); fields remain private.
    pub(crate) fn new(data: &'a [f32], rows: usize, cols: usize)
        -> Result<Self>;

    pub(crate) fn row(&self, index: usize) -> Result<&'a [f32]>;
}
```

This is an API sketch, not a complete `impl`. The returned row is tied to the
input storage lifetime. A constructor must reject shape multiplication overflow
before indexing. Start with contiguous row-major views; a general strided mutable
view requires a separate proof of bounds and non-overlap.
See [lifetimes](https://doc.rust-lang.org/book/ch10-03-lifetime-syntax.html).

Avoid a struct that owns a mapping and also stores references into that same
mapping. It is self-referential and awkward to move safely. Store owned mapping
plus validated offsets/lengths, and derive temporary views from `&self`; or store
owned converted f32 buffers, as the baseline model does. Do not add `'static`,
leak memory, or use `transmute` to make a view compile.

## Structs, enums, newtypes, and validation

Use enums for a finite set of modes, such as `DType`, `StopReason`, or scalar/auto
CPU selection. Pattern matching makes behavior for each mode explicit. Use
`Option` for a genuinely optional value, not for data construction must require.

A `TokenId(u32)` newtype distinguishes vocabulary IDs from positions or counts.
It does not itself prove `id < vocab_size`; that check requires a model's config.
Similarly, separate `RawConfig` from validated `ModelConfig` so a nonzero head
count and supported architecture become constructor invariants.

Use `usize` for indexing and checked conversions from file metadata. Never cast
an arbitrary `u64` offset with `as usize` and assume it fits. Use `checked_mul`,
`checked_add`, and `try_from` for dimensions and byte ranges. Private fields prevent
callers from modifying dimensions after buffers were sized from them.

Do not deserialize directly into a supposedly validated type while bypassing its
constructor. Parse raw fields, validate model semantics, then construct the usable
type. Harmless metadata fields may be tolerated; unsupported fields that change
model computation must produce an explicit error.

## Errors and cleanup

The library returns a typed `Error` with categories such as `Io`, `InvalidConfig`,
`InvalidTensor`, `Unsupported`, `InvalidToken`, `CapacityExceeded`, `Numeric`, and
`InvalidState`. Preserve nested sources; include tensor name, expected/actual
shape, or requested/available capacity where applicable.

`?` propagates an error; it does not automatically roll back state changes. This
is why cache commit is designed explicitly. `Drop` releases owned files,
allocations, and later device handles on ordinary scope exit. Resource cleanup
must not require a caller to remember a manual `close()` after each error path.

Use `unwrap()` in small tests where failure should fail the test. Expected bad
files and user input must return errors. `debug_assert!` is useful for internal
proof checks, but release builds still need validation at untrusted boundaries.
The CLI adds user-facing context and selects exit status without making the
library print or terminate the process.

## Traits, generics, and dispatch

Traits define shared behavior; bounds constrain which types a generic algorithm
can accept. A local trait can describe an operation supported by several concrete
implementations. Rust's coherence rules also constrain where implementations may
be defined. See [traits](https://doc.rust-lang.org/book/ch10-02-traits.html).

Choose a mechanism according to the actual variation:

| Mechanism | Use here | Tradeoff |
|---|---|---|
| Free function | Initial scalar RMSNorm or GEMV | Smallest boundary; no runtime object |
| Concrete struct | `KvCache`, `QwenWeights` | Clear storage and invariants |
| Enum | Built-in sampling or CPU selection modes | Closed set, explicit match arms |
| Function table | Selected scalar/AVX kernel entry points | Indirect call per operation; selection once |
| Generic parameter | Model over real operation implementations later | Static specialization; potentially more compile time/code |
| `dyn Trait` | Optional coarse plugin/diagnostic boundary | Runtime dispatch; trait must support dynamic use |

Do not put virtual dispatch inside each multiply-add. Dispatch once per operation
or execution plan. Generics are not inherently faster at every layer; benchmark
the resulting code and keep the API understandable. Avoid generic abstractions
over all tensor ranks/dtypes/devices before those implementations exist.

For future backends, associated types can connect a backend to its buffer type.
Host slices are appropriate for CPU kernels; they are not an appropriate universal
device storage abstraction. A future backend API must express device identity,
asynchronous completion, capabilities, and transfers in addition to operations.

## Concurrency and unsafe code, later

`Send` concerns transferring a value across threads; `Sync` concerns sharing
references across threads. They are usually derived automatically from fields.
`Arc` provides shared ownership; it does not make arbitrary contents safe to
mutate concurrently. See [Send and Sync](https://doc.rust-lang.org/book/ch16-04-extensible-concurrency-sync-and-send.html).

For CPU parallelism, start with immutable shared weights and disjoint mutable
output rows using scoped work or a persistent pool. Finish all workers before
scratch reuse. Avoid nested parallel loops and atomics for every dot-product
element. Fix reduction partition/order when deterministic behavior is required.
One mutable session is executed by one owner at a time.

Keep scalar math in safe Rust. Later SIMD functions must document instruction
requirements, pointer validity, initialized bounds, alignment, aliasing, and tail
handling. Their safe wrappers validate all preconditions and dispatch only after
detecting every required CPU feature. `#[repr(C)]` controls aspects of layout;
it does not validate arbitrary bytes or make raw pointers safe. The
[Rust Reference's undefined behavior rules](https://doc.rust-lang.org/reference/behavior-considered-undefined.html)
are the language boundary, not suggestions to trade away for speed.

File-backed memory mapping also has a safety contract: mutation of the backing
file can invalidate assumptions even when this process uses a read-only mapping.
Use trusted immutable checkpoint artifacts with an enforced lifetime policy;
otherwise use owned reads. A file hash check alone does not prevent later writes.
See [memmap2 mapping safety](https://docs.rs/memmap2/latest/memmap2/struct.MmapOptions.html#safety).
Decode little-endian BF16 values explicitly; do not reinterpret an arbitrary byte
slice as aligned `f32` storage.

## Practice tied to delivery

| Exercise | Concepts | Acceptance |
|---|---|---|
| Checked matrix view and row access | Slices, lifetimes, private fields | Reject overflow, short storage, invalid row |
| GEMV into caller output | Borrowing, loops, `Result` | Match tiny hand-computed fixtures |
| Parse little-endian tensor bytes | Enums, checked arithmetic | Reject truncation and unsupported dtype |
| Cache append/reset/truncate | Ownership, state invariants | Failure never commits partial layers |
| Greedy sampler | Iterators, floating-point policy | Lowest ID wins a tie; NaN fails |
| Library plus CLI facade | Modules, re-exports, crates | CLI uses only supported public API |
| Parallel output rows, later | `Send`/`Sync`, disjoint mutation | Match scalar output and test tails |

Use compiler messages to identify the mistaken ownership relationship before
changing types. Defer async Rust, procedural macros, advanced pinning, custom
allocators, and complex generic type machinery until a concrete requirement
needs them.
