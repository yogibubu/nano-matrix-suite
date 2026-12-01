"""Cross-process safe persistence primitives for MATRIX GUI state."""

from __future__ import annotations

import json
import os
from pathlib import Path
import tempfile
from typing import Any, Mapping


def atomic_json_write(
    path: Path | str,
    payload: Mapping[str, Any],
    *,
    ensure_ascii: bool = False,
) -> Path:
    """Persist one JSON mapping without sharing a temporary pathname."""

    target = Path(path).expanduser().resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary_name: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=target.parent,
            prefix=f".{target.name}.",
            suffix=".tmp",
            delete=False,
        ) as stream:
            temporary_name = stream.name
            stream.write(
                json.dumps(
                    payload,
                    indent=2,
                    ensure_ascii=ensure_ascii,
                    sort_keys=True,
                )
                + "\n"
            )
            stream.flush()
            os.fsync(stream.fileno())
        Path(temporary_name).replace(target)
        directory_fd = os.open(target.parent, os.O_RDONLY)
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)
    finally:
        if temporary_name is not None:
            Path(temporary_name).unlink(missing_ok=True)
    return target


__all__ = ["atomic_json_write"]
