# Qwen3-0.6B anatomy

This is the model contract for the first engine target. Confirm it against the
pinned checkpoint revision when implementation starts; upstream `main` can move.

## Configuration snapshot

From the official
[`config.json`](https://huggingface.co/Qwen/Qwen3-0.6B/raw/main/config.json):

| Symbol | Meaning | Value |
|---|---|---:|
| `V` | vocabulary size | 151,936 |
| `D` | hidden size | 1,024 |
| `I` | MLP intermediate size | 3,072 |
| `L` | decoder layers | 28 |
| `Hq` | query heads | 16 |
| `Hkv` | key/value heads | 8 |
| `Dh` | head dimension | 128 |
| `eps` | RMSNorm epsilon | `1e-6` |
| `theta` | RoPE base | 1,000,000 |
| dtype | checkpoint weight dtype | BF16 |
| tied | token embedding and LM head | yes |

Notice `Hq * Dh = 2048`, not `D = 1024`. Qwen3's query projection therefore has
a larger output than its hidden input. Never infer projection shapes from a
generic Llama diagram; validate the checkpoint's actual weight shapes.

The model uses grouped-query attention: each KV head serves
`Hq / Hkv = 2` query heads. It also applies RMSNorm independently to each query
and key head before RoPE, an easy detail to miss.

## End-to-end forward pass

For batch size 1 and `T` input token IDs:

```text
token IDs [T]
  -> embedding lookup [T, D]
  -> decoder layer 0
  -> ...
  -> decoder layer L-1
  -> final RMSNorm [T, D]
  -> tied embedding projection [T, V]
  -> select final-position logits [V]
  -> sampler -> next token ID
```

The instruction model expects text formatted with its chat template. Thinking
mode is controlled by prompt formatting, not by a different forward algorithm.
Start with `enable_thinking=false` and a pinned simple prompt to reduce output
length and debugging variance.

## One decoder layer

Let the input be `x` with shape `[T, D]`.

```text
r = x
h = RMSNorm(x)

q = linear_q(h) -> [T, Hq, Dh]
k = linear_k(h) -> [T, Hkv, Dh]
v = linear_v(h) -> [T, Hkv, Dh]

q = RMSNorm_per_head(q)
k = RMSNorm_per_head(k)
q, k = RoPE(q, k, positions)

a = causal_grouped_query_attention(q, k, v)
a = reshape(a, [T, Hq * Dh])
a = output_projection(a) -> [T, D]
x = r + a

r = x
h = RMSNorm(x)
g = gate_projection(h) -> [T, I]
u = up_projection(h)   -> [T, I]
m = SiLU(g) * u
m = down_projection(m) -> [T, D]
x = r + m
```

There are no inference-time dropout operations. Linear layers shown here have no
bias according to the configuration.

## Core equations

### RMSNorm

For a vector `x` of width `n` and learned weight `w`:

```text
rms = sqrt(sum_i(x_i^2) / n + epsilon)
y_i = (x_i / rms) * w_i
```

Accumulate squares in f32 for the baseline. Q/K RMSNorm uses `n = Dh`; decoder
and final norms use `n = D`.

### SiLU and SwiGLU

```text
SiLU(x) = x / (1 + exp(-x))
SwiGLU(h) = SiLU(h W_gate^T) * (h W_up^T)
MLP(h) = SwiGLU(h) W_down^T
```

Verify checkpoint weight orientation rather than silently transposing weights.
PyTorch linear weights conventionally store `[out_features, in_features]`.

### Scaled causal attention

For one query head mapped to its KV head:

```text
scores = Q K^T / sqrt(Dh)
scores[future positions] = -infinity
probs = softmax(scores)
output = probs V
```

Use online/stable softmax or subtract the row maximum. In decode, the new token
has no future positions, so it attends over every cached position including its
newly appended K/V pair.

### RoPE

RoPE rotates pairs of Q/K components by a position-dependent angle. Before
coding, pin whether the reference uses interleaved pairs `(0,1), (2,3), ...` or
split halves; visually similar implementations can be incompatible. Generate a
fixture from the exact Transformers implementation.

## Prefill versus decode shapes

### Prefill

Input contains `T` new tokens. Projections are matrix-matrix operations, and each
attention head produces a triangular `T x T` relation. Do not permanently store
the full attention matrix once correctness is proven.

### Decode

Input contains one new token at absolute position `p`:

```text
q: [Hq, Dh]
new k, v: [Hkv, Dh]
cache k, v per layer: [capacity, Hkv, Dh]
attention scores: [Hq, p + 1]
```

Store cache layout intentionally. Candidate layouts should be benchmarked using
the actual access pattern; the most readable baseline is
`[layer][position][kv_head][head_dim]` with separate K and V buffers.

At BF16, approximate KV bytes per token for this model are:

```text
L * 2(K+V) * Hkv * Dh * 2 bytes
= 28 * 2 * 8 * 128 * 2
= 114,688 bytes = 112 KiB/token
```

Thus a 2,048-token cache for one sequence is about 224 MiB, excluding allocator
rounding and metadata. This calculation should become a unit-tested capacity
function rather than a comment-only assumption.

## Weight and activation validation checklist

- Pin model repository revision and hash downloaded files.
- Enumerate tensor names before defining Rust structs.
- Assert every expected dimension using configuration-derived formulas.
- Confirm tied embedding behavior rather than loading an imagined LM head.
- Compare after embedding, every norm, Q/K/V projection, RoPE, attention, MLP,
  each residual, final norm, and logits while bringing up the baseline.
- Compare cached and uncached execution at each position.
- Keep prompt lengths tiny until the first divergent operation is known.

## Token generation stages

Logits are unnormalized scores. Sampling proceeds conceptually as:

1. apply repetition/presence adjustments if enabled;
2. divide by temperature (unless greedy);
3. filter by top-k/top-p as configured;
4. stable softmax over retained logits;
5. sample using a reproducible PRNG;
6. stop on EOS or length limit;
7. decode bytes incrementally without corrupting partial UTF-8 sequences.

Greedy decoding is `argmax(logits)` and should be implemented first. The Qwen
model card recommends sampling for output quality, but deterministic greedy mode
is indispensable for engine debugging.
