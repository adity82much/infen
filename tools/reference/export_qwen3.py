#!/usr/bin/env python3
"""Export compact float32 Qwen3 activations from the pinned HF checkpoint."""

from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Any


TRANSFORMERS_VERSION = "4.51.0"
TORCH_VERSION = "2.7.0+cpu"
TRANSFORMERS_COMMIT = "0720e206c6ba28887e4d60ef60a6a089f6c1cc76"
QWEN3_SOURCE_SHA256 = "704c914530530a1acb0b443add1f520404e3ac2c28c0ab7e16f80f86cfe8ccb2"
INPUT_IDS = [151644, 8948, 198, 2610, 525, 264]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_checkpoint_manifest(path: Path) -> dict[str, Any]:
    with path.open("rb") as stream:
        manifest = json.load(stream)
    reference = manifest["reference_implementation"]
    if (
        reference["release"] != TRANSFORMERS_VERSION
        or reference["commit"] != TRANSFORMERS_COMMIT
        or reference["qwen3_source_sha256"] != QWEN3_SOURCE_SHA256
    ):
        raise ValueError("checkpoint manifest reference implementation is not the pinned release")
    return manifest


def verify_checkpoint(checkpoint: Path, manifest: dict[str, Any]) -> dict[str, str]:
    expected_revision = manifest["model"]["revision"]
    if checkpoint.name != expected_revision:
        raise ValueError(
            f"checkpoint directory must be named for revision {expected_revision}, "
            f"not {checkpoint.name}"
        )

    hashes: dict[str, str] = {}
    # Only these files participate in model execution. Tokenizer assets are deliberately
    # excluded: fixed token IDs make this oracle independent of tokenizer behavior.
    for name in ("config.json", manifest["safetensors"]["file"]):
        expected = next(item for item in manifest["files"] if item["path"] == name)
        path = checkpoint / name
        if not path.is_file():
            raise ValueError(f"missing checkpoint file: {path}")
        if path.stat().st_size != expected["size"]:
            raise ValueError(f"checkpoint size differs from manifest: {path}")
        actual = sha256(path)
        if actual != expected["sha256"]:
            raise ValueError(f"checkpoint SHA-256 differs from manifest: {path}")
        hashes[name] = actual
    return hashes


def tensor_from_hook(output: Any) -> Any:
    if hasattr(output, "last_hidden_state"):
        return output.last_hidden_state
    if isinstance(output, (tuple, list)):
        if not output:
            raise ValueError("hook produced an empty output")
        return output[0]
    return output


def write_tensor(torch: Any, tensor: Any, path: Path) -> dict[str, Any]:
    value = tensor.detach().to(device="cpu", dtype=torch.float32).contiguous()
    if not bool(torch.isfinite(value).all()):
        raise ValueError(f"non-finite value in {path.name}")
    # NumPy's explicit little-endian dtype makes the fixture portable to big-endian hosts.
    payload = value.numpy().astype("<f4", copy=False).tobytes(order="C")
    with path.open("xb") as stream:
        stream.write(payload)
        stream.flush()
        os.fsync(stream.fileno())
    return {
        "file": path.name,
        "dtype": "float32",
        "byte_order": "little",
        "layout": "C",
        "shape": list(value.shape),
        "elements": value.numel(),
        "bytes": len(payload),
        "sha256": hashlib.sha256(payload).hexdigest(),
    }


def export(checkpoint: Path, output: Path, manifest_path: Path) -> None:
    # Import lazily so --help remains useful in a fixture consumer environment.
    import torch
    import transformers
    from transformers import Qwen3ForCausalLM
    from transformers.models.qwen3 import modeling_qwen3

    if transformers.__version__ != TRANSFORMERS_VERSION:
        raise ValueError(
            f"transformers must be exactly {TRANSFORMERS_VERSION}, got "
            f"{transformers.__version__}"
        )
    if torch.__version__ != TORCH_VERSION:
        raise ValueError(f"torch must be exactly {TORCH_VERSION}, got {torch.__version__}")
    source_path_text = inspect.getsourcefile(modeling_qwen3)
    if source_path_text is None:
        raise ValueError("could not locate transformers Qwen3 source")
    source_hash = sha256(Path(source_path_text))
    if source_hash != QWEN3_SOURCE_SHA256:
        raise ValueError(
            "installed Qwen3 source does not match the pinned transformers commit: "
            f"expected {QWEN3_SOURCE_SHA256}, got {source_hash}"
        )

    manifest = load_checkpoint_manifest(manifest_path)
    checkpoint_hashes = verify_checkpoint(checkpoint, manifest)
    if output.exists():
        raise FileExistsError(f"refusing to replace existing output: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix=f".{output.name}.", dir=output.parent))

    hooks: list[Any] = []
    captured: dict[str, Any] = {}
    try:
        torch.manual_seed(0)
        torch.set_num_threads(1)
        try:
            torch.set_num_interop_threads(1)
        except RuntimeError:
            # PyTorch only permits setting this once per process.
            pass
        torch.use_deterministic_algorithms(True)

        model = Qwen3ForCausalLM.from_pretrained(
            str(checkpoint),
            local_files_only=True,
            torch_dtype=torch.float32,
            attn_implementation="eager",
        )
        model.eval()
        if model.config.model_type != "qwen3":
            raise ValueError(f"expected qwen3 model, got {model.config.model_type!r}")
        if model.config._attn_implementation != "eager":
            raise ValueError(
                f"attention implementation is {model.config._attn_implementation!r}, not eager"
            )
        wrong_dtypes = [name for name, value in model.named_parameters() if value.dtype != torch.float32]
        if wrong_dtypes:
            raise ValueError(f"model parameters were not materialized as float32: {wrong_dtypes[:3]}")

        layers = model.model.layers
        if len(layers) != manifest["safetensors"]["layer_count"]:
            raise ValueError("loaded layer count differs from checkpoint manifest")
        selected_layers = sorted({0, len(layers) // 2, len(layers) - 1})

        def capture(name: str):
            def hook(_module: Any, _inputs: Any, output_value: Any) -> None:
                captured[name] = tensor_from_hook(output_value).detach().clone()

            return hook

        hooks.append(model.model.embed_tokens.register_forward_hook(capture("embedding")))
        for layer_index in selected_layers:
            name = f"layer_{layer_index:02d}_output"
            hooks.append(layers[layer_index].register_forward_hook(capture(name)))
        hooks.append(model.model.norm.register_forward_hook(capture("final_norm")))

        input_ids = torch.tensor([INPUT_IDS], dtype=torch.long, device="cpu")
        attention_mask = torch.ones_like(input_ids)
        with torch.inference_mode():
            result = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                use_cache=False,
                output_attentions=False,
                output_hidden_states=False,
                return_dict=True,
            )
        captured["final_token_logits"] = result.logits[:, -1, :].detach().clone()

        expected_names = {
            "embedding",
            *(f"layer_{index:02d}_output" for index in selected_layers),
            "final_norm",
            "final_token_logits",
        }
        if captured.keys() != expected_names:
            raise ValueError(
                f"activation capture mismatch: expected {sorted(expected_names)}, "
                f"got {sorted(captured)}"
            )

        tensors = {
            name: write_tensor(torch, value, temporary / f"{name}.f32")
            for name, value in captured.items()
        }
        absolute_tolerances = {
            "embedding": 0.000001,
            "layer_00_output": 0.00005,
            "layer_14_output": 0.0005,
            "layer_27_output": 0.002,
            "final_norm": 0.001,
            "final_token_logits": 0.0002,
        }
        for name, tensor in tensors.items():
            tensor["absolute_tolerance"] = absolute_tolerances[name]
            tensor["relative_tolerance"] = 0.0002
        metadata = {
            "schema_version": 1,
            "case": "fixed_token_ids_short_context",
            "input": {
                "input_ids": INPUT_IDS,
                "attention_mask": [1] * len(INPUT_IDS),
                "position_ids": list(range(len(INPUT_IDS))),
                "batch_size": 1,
                "sequence_length": len(INPUT_IDS),
            },
            "reference": {
                "implementation": "huggingface/transformers",
                "transformers_version": transformers.__version__,
                "transformers_commit": TRANSFORMERS_COMMIT,
                "qwen3_source_sha256": source_hash,
                "torch_version": torch.__version__,
                "device": "cpu",
                "parameter_dtype": "float32",
                "attention_implementation": "eager",
                "inference_mode": True,
                "deterministic_algorithms": True,
                "intraop_threads": torch.get_num_threads(),
            },
            "checkpoint": {
                "repository": manifest["model"]["repository"],
                "revision": manifest["model"]["revision"],
                "files": {
                    name: {"sha256": digest}
                    for name, digest in sorted(checkpoint_hashes.items())
                },
            },
            "selection": {
                "layer_outputs": selected_layers,
                "logits": "last sequence position only",
            },
            "tolerances": {
                "absolute": 0.0005,
                "relative": 0.0002,
                "basis": (
                    "f32 scalar reductions versus one-thread PyTorch eager BLAS; "
                    "per-boundary absolute limits grow only for accumulated, "
                    "unnormalized residual states"
                ),
            },
            "tensors": tensors,
        }
        metadata_path = temporary / "manifest.json"
        with metadata_path.open("x", encoding="utf-8", newline="\n") as stream:
            json.dump(metadata, stream, indent=2, sort_keys=True)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())

        # The complete directory becomes visible at once. The preflight check plus rename
        # intentionally refuses normal replacement; a concurrent creator also causes failure.
        temporary.rename(output)
    except BaseException:
        shutil.rmtree(temporary, ignore_errors=True)
        raise
    finally:
        for handle in hooks:
            handle.remove()


def main() -> int:
    script_dir = Path(__file__).resolve().parent
    repository = script_dir.parent.parent
    manifest = script_dir / "checkpoint-manifest.json"
    pinned_revision = "c1899de289a04d12100db370d81485cdf75e47ca"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=repository / "checkpoints" / "Qwen3-0.6B" / pinned_revision,
        help="local pinned checkpoint directory",
    )
    parser.add_argument("--output", type=Path, required=True, help="new output directory")
    parser.add_argument("--manifest", type=Path, default=manifest)
    args = parser.parse_args()
    export(args.checkpoint.resolve(), args.output.resolve(), args.manifest.resolve())
    print(f"exported Qwen3 reference fixture to {args.output.resolve()}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (ImportError, OSError, RuntimeError, KeyError, TypeError, ValueError) as error:
        print(f"export failed: {error}", file=sys.stderr)
        raise SystemExit(1)
