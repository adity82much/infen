# Checkpoint reference tools

## Separate Qwen3-1.7B experiment (Windows or Python)

`qwen3-1.7b-manifest.json` pins the official two-shard checkpoint and all matching
assets. The standard-library downloader validates file sizes, LFS SHA-256 values
or ordinary Git blob hashes; it writes a SHA-256 receipt beside the model. It
does not merge or quantize the official files and does not replace corrupt final
files silently. Partial transfers resume in bounded HTTP range requests.

```powershell
python tools/reference/download_checkpoint.py
python tools/reference/download_checkpoint.py --verify-only
```

Use `--directory DIRECTORY` for another asset root. The engine validates the
index, each safetensors file, model inventory and tied-head equality on loading.
The old `verify_checkpoint.py` and Python oracle exporter below remain pinned
to **0.6B**; they are not full numerical-parity evidence for 1.7B.

## Original pinned Qwen3-0.6B reference

The manifest pins every file used for the first Qwen3 engine target. Model
assets belong in `checkpoints/`, which is ignored by this repository; no weight
file belongs in `tools/` or `tests/`.

Download and verify the pinned revision:

```sh
tools/reference/download_checkpoint.sh
```

Choose another asset root either explicitly or through the environment:

```sh
tools/reference/download_checkpoint.sh --asset-dir /path/to/ignored/assets
INFEN_ASSET_DIR=/path/to/ignored/assets tools/reference/download_checkpoint.sh
```

A custom asset root should also be excluded from its enclosing version control
repository. The downloader itself does not invoke Git. It downloads into a
temporary sibling directory, verifies all byte sizes, SHA-256 values, and the
safetensors header, then renames the complete directory into place. It refuses
to replace an existing destination.

Verify an already downloaded directory and print its aggregate tensor
inventory:

```sh
tools/reference/download_checkpoint.sh --verify-only \
  checkpoints/Qwen3-0.6B/c1899de289a04d12100db370d81485cdf75e47ca

tools/reference/verify_checkpoint.py --inventory \
  checkpoints/Qwen3-0.6B/c1899de289a04d12100db370d81485cdf75e47ca
```

The verifier streams each file through SHA-256. For safetensors structure it
reads the 8-byte length prefix and JSON header, checks tensor byte counts and
contiguous offsets, and does not materialize weight data.

## Exporting numerical reference activations

`export_qwen3.py` creates a compact, independent oracle for the Rust forward
pass. It requires CPython with PyTorch and exactly `transformers==4.51.0`; it
does not download or install anything. The exporter rejects a different
Transformers version or Qwen3 source file, and verifies the pinned config and
model SHA-256 values before loading the checkpoint.

Run it from the repository root after downloading the checkpoint:

```sh
python3 tools/reference/export_qwen3.py \
  --output /tmp/qwen3-0.6b-reference-data
```

An explicit checkpoint location may be supplied when assets are elsewhere:

```sh
python3 tools/reference/export_qwen3.py \
  --checkpoint /path/to/Qwen3-0.6B/c1899de289a04d12100db370d81485cdf75e47ca \
  --output /tmp/qwen3-0.6b-reference-data
```

The output path must not exist. Execution uses CPU float32 parameters, eager
attention, inference mode, deterministic algorithms, and one intra-op thread.
Fixed token IDs avoid any tokenizer dependency. The exporter writes to a
temporary sibling directory and renames it only after every binary and the
manifest have been flushed successfully.

The resulting directory contains:

- `manifest.json`, with input IDs, positions, exact model and implementation
  provenance, tensor shapes, byte counts, dtypes, layouts, and SHA-256 values;
- `embedding.f32`, the embedding output for all six input positions;
- `layer_00_output.f32`, `layer_14_output.f32`, and
  `layer_27_output.f32`, the post-residual outputs of selected decoder layers;
- `final_norm.f32`, the final normalized hidden states; and
- `final_token_logits.f32`, logits for only the last input position.

All tensor files are contiguous little-endian float32. Keeping only the final
position's logits avoids a redundant all-position vocabulary dump while still
checking the complete output projection.

Run the Rust comparison in release mode:

```sh
cargo run --release --features checkpoint-parity --bin checkpoint_parity -- \
  checkpoints/Qwen3-0.6B/c1899de289a04d12100db370d81485cdf75e47ca \
  /tmp/qwen3-0.6b-reference-data
```

The runner compares embedding output, decoder layers 0, 14, and 27, final
normalization, and final-token logits. It then separately prefills five tokens
and decodes the sixth through the KV cache, comparing those logits to the
independent full-prefix oracle. It also requires greedy token and margin parity.
The fixture records boundary-specific tolerances: early boundaries and logits
remain tight, while unnormalized late residual states allow the measured f32
reduction-order accumulation documented in the manifest.
