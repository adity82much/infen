# 0003 — Pin Qwen3-0.6B checkpoint and reference semantics

Status: Accepted for the correctness-first CPU baseline

## Context / problem

The first inference target needs one immutable model artifact and one precise
reference implementation. Names such as `Qwen3-0.6B` and URLs containing
`main` are insufficient: repository contents and library behavior can change.
Small differences in tensor geometry, tied-weight storage, or rotary position
embedding (RoPE) layout can produce plausible but incorrect output.

Full model weights must remain outside version control. Ordinary CI should be
able to inspect the committed provenance without downloading 1.50 GB, while a
developer with the asset should be able to verify every byte and the complete
safetensors inventory.

## Decision

Use Hugging Face repository
[`Qwen/Qwen3-0.6B`](https://huggingface.co/Qwen/Qwen3-0.6B/tree/c1899de289a04d12100db370d81485cdf75e47ca)
at immutable revision `c1899de289a04d12100db370d81485cdf75e47ca`.
The authoritative file sizes and SHA-256 values are recorded in
[`checkpoint-manifest.json`](../../tools/reference/checkpoint-manifest.json).
The nine files total 1,519,207,673 bytes; `model.safetensors` is 1,503,300,328
bytes. The default download location is the repository's ignored
`checkpoints/` directory and can be changed with `--asset-dir` or
`INFEN_ASSET_DIR`. A custom location is the operator's responsibility to keep
outside version control.

Use Hugging Face Transformers 4.51.0 as the first numerical oracle. The release
tag resolves to commit
[`0720e206c6ba28887e4d60ef60a6a089f6c1cc76`](https://github.com/huggingface/transformers/tree/0720e206c6ba28887e4d60ef60a6a089f6c1cc76).
The pinned
[`modeling_qwen3.py`](https://github.com/huggingface/transformers/blob/0720e206c6ba28887e4d60ef60a6a089f6c1cc76/src/transformers/models/qwen3/modeling_qwen3.py)
has SHA-256
`704c914530530a1acb0b443add1f520404e3ac2c28c0ab7e16f80f86cfe8ccb2`.
Initial numerical fixtures will use eager attention and explicit f32 model
conversion. BF16 execution, fused attention, or another Transformers version
constitutes a different reference suite and must be recorded separately.

The checkpoint and pinned source establish these engine requirements:

- Architecture: 28 decoder layers; hidden width 1,024; MLP width 3,072;
  16 query heads; 8 key/value heads; head width 128; vocabulary 151,936.
- Attention projections use `[out_features, in_features]`: Q is
  `[2048,1024]`, K and V are `[1024,1024]`, and O is `[1024,2048]`.
- Q and K receive per-head RMSNorm of width 128 after projection and before
  RoPE. Decoder norms use width 1,024 and epsilon `1e-6`.
- RoPE uses base 1,000,000 with no scaling in this checkpoint. Transformers
  duplicates the half-width frequency vector as `cat(freqs, freqs)` and rotates
  split halves as `cat(-x[half:], x[:half])`. Therefore dimensions pair as
  `(i, i + head_dim/2)`; adjacent `(0,1), (2,3)` interleaving is incompatible.
- The checkpoint declares a maximum of 40,960 positions. The tokenizer's
  `model_max_length` is 131,072 and does not override the model limit.
- All 311 stored tensors are BF16. The header is 35,552 bytes and describes a
  contiguous 1,503,264,768-byte payload. The shape inventory is:

| Shape | Count | Meaning |
|---|---:|---|
| `[128]` | 56 | per-layer Q/K norms |
| `[1024]` | 57 | two decoder norms per layer plus final norm |
| `[1024,1024]` | 56 | per-layer K/V projections |
| `[1024,2048]` | 28 | attention output projections |
| `[1024,3072]` | 28 | MLP down projections |
| `[2048,1024]` | 28 | query projections |
| `[3072,1024]` | 56 | MLP gate/up projections |
| `[151936,1024]` | 2 | token embedding and LM head |

Although `tie_word_embeddings` is true, this serialized artifact includes both
`lm_head.weight` and `model.embed_tokens.weight`. Their 311,164,928-byte regions
are byte-for-byte equal. The loader may share one materialized copy after it
has validated equality, but it must accept and validate both stored entries.
The file contains 751,632,384 BF16 values including the duplicate head, or
596,049,920 values after logical tying.

Use [`download_checkpoint.sh`](../../tools/reference/download_checkpoint.sh) to
stage downloads, verify sizes and hashes, inspect the safetensors header, and
atomically publish a complete directory. Use `--verify-only DIR` for an existing
copy. The verifier streams file hashes and reads only the 8-byte prefix plus
the JSON header for inventory validation; it does not load tensor payloads.

## Alternatives considered

- Following the model repository's `main` branch was rejected because neither
  assets nor model metadata would be reproducible.
- Using only the model name and Transformers package version was rejected
  because release tags and source behavior require immutable resolution and
  source verification.
- Treating RoPE as adjacent interleaved pairs was rejected by the pinned Qwen3
  implementation's explicit split-half rotation.
- Committing the weights or derived full-model fixtures was rejected because of
  repository size and reviewability. Tiny numerical fixtures remain suitable
  for version control.

## Consequences

Correctness work has a fixed checkpoint, tensor schema, tokenizer, chat
template, and RoPE convention. Full-checkpoint tests can distinguish a missing
optional asset from a corrupt one. The reference costs about 1.52 GB to
download and hashing it takes measurable time, so ordinary CI should validate
the manifest and tiny fixtures while full verification remains an explicit
integration step.

The source checkpoint duplicates a logically tied 296.75 MiB BF16 matrix.
Validation must account for both file regions even if runtime ownership avoids
the duplicate allocation. Future fixture exporters must record their library
versions, precision, attention backend, input IDs, positions, names, shapes,
layouts, and tolerances; the initial policy is captured in
[`qwen3-0.6b-reference.json`](../../tests/fixtures/qwen3-0.6b-reference.json).

## Evidence and acceptance tests

- SHA-256 and byte size validation succeeds for all nine local files.
- Header-only inspection validates all 311 tensor byte lengths, contiguous
  non-overlapping offsets, dtype counts, shape counts, and final payload size.
- Bytewise comparison establishes equality of the two stored tied-weight
  regions.
- The official Transformers 4.51.0 annotated tag resolves through GitHub to
  commit `0720e206c6ba28887e4d60ef60a6a089f6c1cc76`; its pinned Qwen3 source
  supplies the RMSNorm placement and split-half RoPE evidence above.
- Downloader failure leaves only its temporary staging directory, which its
  signal/exit trap removes. It never replaces an existing invalid destination.

## Revisit trigger

Create a new decision record or manifest revision before changing the model
revision, tokenizer assets, reference commit, execution precision, attention
backend, or RoPE semantics. Revisit runtime sharing of the tied matrices after
the loader can validate aliases and measured memory use.
