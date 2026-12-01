"""Filesystem cataloguing for generic MATRIX artifacts."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Iterable


def catalog_artifacts(root: str | Path, *, suffixes: Iterable[str] = (".json", ".npy", ".npz", ".csv")) -> dict[str, object]:
    base = Path(root).expanduser().resolve()
    allowed = {str(suffix).lower() for suffix in suffixes}
    entries = []
    for path in sorted(path for path in base.rglob("*") if path.is_file() and path.suffix.lower() in allowed):
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        entry: dict[str, object] = {"path": str(path.relative_to(base)), "bytes": path.stat().st_size, "sha256": digest, "suffix": path.suffix.lower()}
        if path.suffix.lower() == ".json":
            try:
                payload = json.loads(path.read_text(encoding="utf-8"))
                if isinstance(payload, dict): entry["schema"] = payload.get("schema")
            except (OSError, json.JSONDecodeError): entry["schema"] = None
        entries.append(entry)
    return {"schema": "matrix.niobe.artifact_catalog.v1", "root": str(base), "artifact_count": len(entries), "artifacts": entries}
