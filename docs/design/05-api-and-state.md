# API, storage, and state contracts

These signatures describe a proposed API. They intentionally omit implementations
and are not compile-ready source. Use the behavioral contracts to guide code and
tests; evolve names while the first working vertical slice establishes the API.

## Public boundary

```rust,ignore
impl Engine {
    pub fn load(path: &Path, options: LoadOptions) -> Result<Self>;
    pub fn session(&self, options: SessionOptions) -> Result<Session<'_>>;
}

impl Session<'_> {
    pub fn prefill(&mut self, prompt: &[TokenId]) -> Result<()>;
    pub fn next_token(&mut self) -> Result<Step>;
    pub fn reset(&mut self);
    pub fn stats(&self) -> SessionStats;
}

pub enum Step {
    Token(TokenId),
    Finished(StopReason),
}
```

`LoadOptions` selects supported weight representation and CPU dispatch mode;
`SessionOptions` includes context capacity, maximum prefill chunk size, and a
validated `GenerationConfig`. Sampling config, seed, maximum new tokens, and stop
IDs are fixed for a generation run. The first public session borrows immutable
model/tokenizer references and owns mutable state.

The token-level API keeps tokenizer and numerical tests independent. Add a
convenience text/chat entry point that formats/tokenizes and delegates to it.
That wrapper must preserve the same limits and stop behavior. Do not define the
core forward API in terms of text strings.

`prefill` is legal only in an empty/reset session; it requires a nonempty prompt,
valid IDs, and `prompt.len() <= capacity`. Raw empty input is an error unless the
caller explicitly supplies a supported BOS/template sequence. Do not silently
inject special tokens to fix it. For zero requested new tokens, the high-level
generation wrapper can finish immediately and avoid prefill.

After successful prefill, stored logits predict the first new token. Repeated
`next_token` calls produce non-stop tokens until a configured stop or limit.
After `Finished`, return the same finish reason without changing state. Repeated
prefill without reset returns `InvalidState`.

## Off-by-one behavior of generation

Cache length counts tokens already processed by the model, not every token
sampled or emitted. Keep one optional `pending_token` explicit.

```text
prefill prompt [a,b,c]
  committed KV length = 3; logits predict d
next_token()
  sample d; emit d; pending = d; KV length still 3
next_token()
  consume d at position 3; commit KV length = 4
  logits predict e; sample e; emit e; pending = e
```

A generated EOS/stop ID ends the run and is not emitted as text or appended to
KV. The last emitted token at a length limit also need not be run through the
model. Keep sampled/emitted counts and committed input length separate in stats.

Algorithm for `next_token`:

1. Return the terminal reason if already finished; reject unprefilled state.
2. If the emitted-token limit is reached, finish before consuming a pending token.
3. If there is a pending emitted token, ensure one cache slot is available, run
   `decode_one`, then clear pending only after a successful commit.
4. Sample the current logits using the configured policy.
5. If the token is a stop ID, finish. Otherwise record and return it, increment
   emitted count, and set it as pending.

At a full cache, one token can still be sampled from already available final
logits. Continuing after that token requires another input position and finishes
with `ContextLimit`. Thus with `P` prompt tokens and `G >= 1` emitted tokens,
the model consumes `P+G-1` positions. Document this explicitly in CLI help;
reject prompt lengths above capacity, and report whether context or generation
limit caused termination. Do not promise `P+G` KV writes for `G` emissions.

Token history includes the prompt and emitted tokens for repetition rules. Reserve
for the largest allowed history, including the one pending output token beyond
committed positions. `reset` clears logical state, counts, pending text bytes,
cache length, and restores the configured RNG seed without reallocating buffers.
It does not securely erase retained memory; secure zeroization is outside v0.1.

## Internal model boundary

```rust,ignore
impl Qwen3 {
    pub(crate) fn prefill_chunk(
        &self,
        tokens: &[TokenId],
        cache: &mut KvCache,
        scratch: &mut Scratch,
        logits: &mut [f32],
    ) -> Result<()>;

    pub(crate) fn decode_one(
        &self,
        token: TokenId,
        cache: &mut KvCache,
        scratch: &mut Scratch,
        logits: &mut [f32],
    ) -> Result<()>;
}
```

Derive absolute positions from the committed cache length; do not let a caller
supply an unrelated `position`. The model sees only the correct cache/config
pair created by session construction. Output logits have exact length `V` and
are fully overwritten on success. Their contents are unspecified after failure;
the session must not sample them until another successful forward call.

Keep the uncached full-prefix function in a reference/test path with independent
attention indexing. Sharing primitives is acceptable, but avoid making the only
cache oracle call the same cached implementation internally.

## KV cache representation

Baseline layout: two separate initialized f32 buffers, K and V, each logically
`[L,C,Hkv,Dh]`. For either buffer:

```text
offset(layer, position, head, dim)
  = (((layer * C + position) * Hkv + head) * Dh + dim)
```

Validate allocation products once and check slice ranges. Store rotated K and
unrotated V. The cache has one global committed length, private capacity, and
fixed model dimensions. It exposes layer/position regions through checked views;
callers cannot modify length or create aliased mutable views directly.

## Transactional writes without copying the prefix

For `N` new input tokens beginning at committed length `p`:

1. Preflight token IDs, `p+N` overflow/capacity, output length, scratch capacity,
   and all other expected structural failures before writing.
2. Acquire a transaction/guard reserving `[p,p+N)` while keeping committed length
   at `p`. For each layer, write all its new K/V before that layer's attention
   reads the candidate prefix. The guard provides the candidate end and masking
   limits internally; ordinary cache readers see only committed positions.
3. Run all layers and final projection. Detect numeric failures before exposing
   logits as successful.
4. Commit length `p+N` only after the whole forward call succeeds.
5. On error, drop the guard without committing. Old prefix `[0,p)` is unchanged.
   Partial writes beyond it remain inaccessible and are overwritten completely
   by any retry. Scratch and candidate logits need no rollback because they are
   invalid after a failed call.

The guard borrows the cache mutably so another call cannot observe candidate
positions. All writes use the same base/end; never increment global length once
per layer. A guard's `Drop` need only leave metadata unchanged, not copy or clear
hundreds of megabytes. `commit` consumes the guard so it cannot commit twice.

Session-level prefill can run several internal chunks. If a later chunk fails,
the public prefill operation resets to Empty, invalidates logits, and sets cache
length to zero. Previously committed chunks from that attempt are no longer a
usable public prefix. This supplies a simple all-or-empty public contract while
keeping each internal forward operation transactional.

For one-token decode failure, retain the prior pending token, prior committed
length, and RNG state (sampling has not started). Permit a retry for recoverable
CPU errors; persistent numeric errors require reset or correction. Do not attempt
to recover arbitrary panics as if they were typed errors. Later device failures
require synchronization/cancellation before buffer reuse and may poison the
session until recreated.

`truncate(n)` is an internal/test operation: require `n <= committed_len`, then
hide all later positions. Truncating cache alone does not restore sampler RNG,
history, pending token, or logits; do not expose it as a general conversation
rollback API. That needs a separate snapshot/recomputation contract.

## Kernel and numeric contracts

| Operation | Contract |
|---|---|
| Linear | Row-major `[out,in]`; complete overwrite; explicit batch rows |
| RMSNorm | Accumulate squares in f32, apply epsilon before square root |
| RoPE | Exact pinned split/interleaved convention and absolute positions |
| Softmax | Subtract row maximum; require at least one unmasked finite score |
| Attention | Own K/V included, future positions excluded, GQA head mapping fixed |
| Residual | Explicit in-place destination; branch remains readable during addition |

Boundary validation rejects shape errors before writes. Internal numerical failure
can leave output partially written; callers treat it as invalid. Masking may
introduce negative infinity in softmax, but unexpected NaN, positive infinity,
or an all-masked row is an error in the correctness path. Do not renormalize
invalid data silently.

For optimized paths, preserve a diagnostic mode with finite-value checks and
intermediate exports. Record any change in accumulation order or precision and
re-run tolerance/greedy-margin tests. A debug-only assertion is not the validation
of an external buffer or malformed checkpoint.

## Sampling and incremental output

Greedy chooses the lowest token ID among equal maximum finite logits. Validate
the whole logit vector so a later NaN does not slip past a running maximum.
Stochastic sampling is added after greedy parity with explicit seeded RNG.

Validate temperature as finite and positive for stochastic mode; use a separate
greedy mode rather than dividing by zero. Validate `top_k` and `top_p` against
documented ranges. For top-p, sort candidates descending with token ID as the
tie-breaker and include the candidate that crosses the cumulative threshold.
Apply penalties to reusable scratch logits, preserving the model's original
logits for diagnostics. Specify repetition windows and formulas when implemented.

Reserve candidate/probability storage during preparation. Use an allocation-free
sorting approach over that storage if claiming allocation-free sampling. Pin RNG
algorithm and dependency version in fixtures; equal seeds are not a cross-library
promise of equal token streams.

Token byte fragments can split a UTF-8 scalar across tokens. The incremental
decoder keeps incomplete bytes, emits only valid complete text, and flushes a
final invalid fragment according to the pinned tokenizer's decode policy.
Differential-test the complete bytes/text behavior, including special tokens.
Streaming each token through `String::from_utf8_lossy` independently corrupts
otherwise valid sequences spanning token boundaries.

Keep output side effects outside `next_token`. A callback adapter first obtains
a token, then decodes and writes it. If writing fails, return the I/O error with
the already-advanced generation status and end that adapter run; no automatic
retry or resampling. String stop sequences are deferred until the decoder can
buffer their maximum suffix length so a stop string is not partially emitted.
