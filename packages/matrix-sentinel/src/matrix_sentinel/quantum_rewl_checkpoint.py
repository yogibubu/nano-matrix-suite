"""Portable, non-pickle persistence for integer quantum REWL checkpoints."""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
import tempfile

import numpy as np


_SCHEMA = "matrix.sentinel.quantum_rewl_checkpoint.v1"


def save_quantum_rewl_checkpoint(path, checkpoint):
    """Atomically save a sampler checkpoint as compressed NPZ plus JSON metadata.

    The file is loaded with ``allow_pickle=False``. Arrays, including complex
    observable sums, are stored as native NPZ arrays; mappings and scalar
    metadata are encoded in a small JSON manifest.
    """
    if not isinstance(checkpoint, dict):
        raise TypeError("checkpoint must be a dictionary")
    arrays = {}

    def encode(value):
        if isinstance(value, np.ndarray):
            key = f"array_{len(arrays):06d}"
            arrays[key] = value
            return {"__array__": key}
        if isinstance(value, np.generic):
            return encode(value.item())
        if isinstance(value, dict):
            if not all(isinstance(key, str) for key in value):
                raise TypeError("checkpoint mapping keys must be strings")
            return {key: encode(item) for key, item in value.items()}
        if isinstance(value, (list, tuple)):
            return {"__tuple__": [encode(item) for item in value]} if isinstance(value, tuple) else [encode(item) for item in value]
        if isinstance(value, complex):
            return {"__complex__": [float(value.real), float(value.imag)]}
        if isinstance(value, float) and not math.isfinite(value):
            return {"__float__": "nan" if math.isnan(value) else ("inf" if value > 0 else "-inf")}
        if value is None or isinstance(value, (str, bool, int, float)):
            return value
        raise TypeError(f"unsupported checkpoint value: {type(value).__name__}")

    manifest = json.dumps({"schema": _SCHEMA, "checkpoint": encode(checkpoint)}, allow_nan=False)
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=target.parent, prefix=f".{target.name}.", suffix=".tmp", delete=False) as handle:
            temporary = Path(handle.name)
            np.savez_compressed(handle, __manifest__=np.frombuffer(manifest.encode("utf-8"), dtype=np.uint8), **arrays)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, target)
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()


def load_quantum_rewl_checkpoint(path):
    """Load a checkpoint written by :func:`save_quantum_rewl_checkpoint`."""
    with np.load(Path(path), allow_pickle=False) as archive:
        if "__manifest__" not in archive:
            raise ValueError("checkpoint is missing its manifest")
        manifest = json.loads(archive["__manifest__"].tobytes().decode("utf-8"))
        if manifest.get("schema") != _SCHEMA:
            raise ValueError("unsupported quantum REWL checkpoint schema")

        def decode(value):
            if isinstance(value, dict):
                if set(value) == {"__array__"}:
                    key = value["__array__"]
                    if key not in archive:
                        raise ValueError(f"checkpoint array is missing: {key}")
                    return np.array(archive[key], copy=True)
                if set(value) == {"__tuple__"}:
                    return tuple(decode(item) for item in value["__tuple__"])
                if set(value) == {"__complex__"}:
                    return complex(*value["__complex__"])
                if set(value) == {"__float__"}:
                    return {"nan": float("nan"), "inf": float("inf"), "-inf": float("-inf")}[value["__float__"]]
                return {key: decode(item) for key, item in value.items()}
            if isinstance(value, list):
                return [decode(item) for item in value]
            return value

        checkpoint = decode(manifest.get("checkpoint"))
        if not isinstance(checkpoint, dict):
            raise ValueError("checkpoint payload is not a mapping")
        return checkpoint
