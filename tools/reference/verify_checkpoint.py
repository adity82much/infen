#!/usr/bin/env python3
"""Verify pinned checkpoint files and inspect safetensors metadata only."""

from __future__ import annotations

import argparse
import hashlib
import json
import struct
import sys
from collections import Counter
from pathlib import Path


DTYPE_BYTES = {
    "BOOL": 1,
    "U8": 1,
    "I8": 1,
    "F8_E4M3": 1,
    "F8_E5M2": 1,
    "I16": 2,
    "U16": 2,
    "F16": 2,
    "BF16": 2,
    "I32": 4,
    "U32": 4,
    "F32": 4,
    "F64": 8,
    "I64": 8,
    "U64": 8,
}


def fail(message: str) -> None:
    raise ValueError(message)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def product(shape: list[int]) -> int:
    result = 1
    for dimension in shape:
        if not isinstance(dimension, int) or dimension < 0:
            fail(f"invalid tensor dimension: {dimension!r}")
        result *= dimension
    return result


def inspect_safetensors(path: Path) -> tuple[dict[str, object], dict[str, dict[str, object]]]:
    file_size = path.stat().st_size
    with path.open("rb") as stream:
        prefix = stream.read(8)
        if len(prefix) != 8:
            fail(f"{path}: truncated safetensors length prefix")
        header_size = struct.unpack("<Q", prefix)[0]
        if header_size > file_size - 8:
            fail(f"{path}: header length {header_size} exceeds file size")
        try:
            header = json.loads(stream.read(header_size))
        except (json.JSONDecodeError, UnicodeDecodeError) as error:
            fail(f"{path}: invalid safetensors JSON header: {error}")

    if not isinstance(header, dict):
        fail(f"{path}: safetensors header must be an object")
    metadata = header.pop("__metadata__", {})
    tensors: list[tuple[int, int, str]] = []
    dtype_counts: Counter[str] = Counter()
    shape_counts: Counter[str] = Counter()
    tensor_specs: dict[str, dict[str, object]] = {}
    for name, descriptor in header.items():
        if not isinstance(name, str) or not isinstance(descriptor, dict):
            fail(f"{path}: invalid tensor entry {name!r}")
        dtype = descriptor.get("dtype")
        shape = descriptor.get("shape")
        offsets = descriptor.get("data_offsets")
        if dtype not in DTYPE_BYTES:
            fail(f"{path}: {name}: unsupported dtype {dtype!r}")
        if not isinstance(shape, list):
            fail(f"{path}: {name}: shape must be an array")
        if (
            not isinstance(offsets, list)
            or len(offsets) != 2
            or not all(isinstance(value, int) for value in offsets)
        ):
            fail(f"{path}: {name}: invalid data offsets")
        start, end = offsets
        expected_bytes = product(shape) * DTYPE_BYTES[dtype]
        if start < 0 or end < start or end - start != expected_bytes:
            fail(
                f"{path}: {name}: offset span {start}:{end} does not match "
                f"{expected_bytes} bytes"
            )
        tensors.append((start, end, name))
        tensor_specs[name] = {"dtype": dtype, "shape": shape}
        dtype_counts[dtype] += 1
        shape_counts[json.dumps(shape, separators=(",", ":"))] += 1

    cursor = 0
    for start, end, name in sorted(tensors):
        if start != cursor:
            fail(f"{path}: gap or overlap before {name}: expected {cursor}, got {start}")
        cursor = end
    payload_size = file_size - 8 - header_size
    if cursor != payload_size:
        fail(f"{path}: tensor data ends at {cursor}, payload has {payload_size} bytes")

    summary = {
        "header_size": header_size,
        "payload_size": payload_size,
        "tensor_count": len(tensors),
        "metadata": metadata,
        "dtype_counts": dict(sorted(dtype_counts.items())),
        "shape_counts": dict(sorted(shape_counts.items())),
    }
    return summary, tensor_specs


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path, help="directory containing checkpoint files")
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path(__file__).with_name("checkpoint-manifest.json"),
    )
    parser.add_argument("--inventory", action="store_true", help="print safetensors summary as JSON")
    args = parser.parse_args()

    with args.manifest.open("rb") as stream:
        manifest = json.load(stream)
    errors: list[str] = []
    for expected in manifest["files"]:
        path = args.checkpoint / expected["path"]
        if not path.is_file():
            errors.append(f"missing: {path}")
            continue
        actual_size = path.stat().st_size
        if actual_size != expected["size"]:
            errors.append(f"size: {path}: expected {expected['size']}, got {actual_size}")
            continue
        actual_hash = sha256(path)
        if actual_hash != expected["sha256"]:
            errors.append(f"sha256: {path}: expected {expected['sha256']}, got {actual_hash}")

    if errors:
        for error in errors:
            print(error, file=sys.stderr)
        return 1

    safetensors, tensor_specs = inspect_safetensors(
        args.checkpoint / manifest["safetensors"]["file"]
    )
    expected_safetensors = {
        key: manifest["safetensors"][key]
        for key in (
            "header_size",
            "payload_size",
            "tensor_count",
            "metadata",
            "dtype_counts",
            "shape_counts",
        )
    }
    if safetensors != expected_safetensors:
        print("safetensors inventory differs from manifest", file=sys.stderr)
        print(json.dumps(safetensors, indent=2, sort_keys=True), file=sys.stderr)
        return 1

    expected_specs = {
        tensor["name"]: {"dtype": tensor["dtype"], "shape": tensor["shape"]}
        for tensor in manifest["safetensors"]["fixed_tensors"]
    }
    for layer in range(manifest["safetensors"]["layer_count"]):
        for tensor in manifest["safetensors"]["per_layer_tensors"]:
            name = f"model.layers.{layer}.{tensor['suffix']}"
            expected_specs[name] = {"dtype": tensor["dtype"], "shape": tensor["shape"]}
    if tensor_specs != expected_specs:
        missing = sorted(expected_specs.keys() - tensor_specs.keys())
        unexpected = sorted(tensor_specs.keys() - expected_specs.keys())
        changed = sorted(
            name
            for name in expected_specs.keys() & tensor_specs.keys()
            if expected_specs[name] != tensor_specs[name]
        )
        print(
            f"tensor schema differs from manifest: missing={missing}, "
            f"unexpected={unexpected}, changed={changed}",
            file=sys.stderr,
        )
        return 1

    if args.inventory:
        print(json.dumps(safetensors, indent=2, sort_keys=True))
    print(
        f"verified {len(manifest['files'])} files, {safetensors['tensor_count']} tensors "
        f"at {manifest['model']['revision']}"
    )
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, KeyError, TypeError, ValueError) as error:
        print(f"verification failed: {error}", file=sys.stderr)
        raise SystemExit(1)
