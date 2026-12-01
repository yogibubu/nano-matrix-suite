"""Portable array and report adapters."""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np


def load_array(path: str | Path, *, key: str | None = None) -> np.ndarray:
    target = Path(path); suffix = target.suffix.lower()
    if suffix == ".npy": return np.load(target, allow_pickle=False)
    if suffix == ".npz":
        loaded = np.load(target, allow_pickle=False)
        try:
            chosen = key or (loaded.files[0] if len(loaded.files) == 1 else None)
            if chosen is None: raise ValueError("select a key in multi-array archive")
            return np.asarray(loaded[chosen])
        finally: loaded.close()
    if suffix == ".csv": return np.loadtxt(target, delimiter=",")
    if suffix == ".json":
        payload = json.loads(target.read_text(encoding="utf-8"))
        if key is not None: payload = payload[key]
        elif isinstance(payload, dict) and "values" in payload: payload = payload["values"]
        return np.asarray(payload)
    raise ValueError(f"unsupported array format: {suffix}")


def load_report(path: str | Path) -> dict[str, object]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(payload, dict): raise ValueError("report must be a JSON object")
    return payload


def iter_array_blocks(path: str | Path, *, block_rows: int = 4096, key: str | None = None):
    """Yield row blocks, using NPY memory mapping when available."""

    if block_rows < 1:
        raise ValueError("block_rows must be positive")
    target = Path(path)
    if target.suffix.lower() == ".npy":
        array = np.load(target, mmap_mode="r", allow_pickle=False)
    else:
        array = load_array(target, key=key)
    if array.ndim == 0:
        raise ValueError("array blocks require at least one dimension")
    for start in range(0, array.shape[0], block_rows):
        yield np.asarray(array[start : start + block_rows])
