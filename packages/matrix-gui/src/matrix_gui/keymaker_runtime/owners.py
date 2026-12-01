"""Owner command resolution without importing scientific implementations."""

from __future__ import annotations

from pathlib import Path
import sys

from .contracts import OwnerCommand


def owner_command(owner: str, request: Path | str) -> OwnerCommand:
    normalized = str(owner).strip().casefold()
    if normalized not in {"sentinel", "mifune"}:
        raise ValueError(f"unsupported scientific owner: {owner}")
    return OwnerCommand(
        normalized.upper(),
        (sys.executable, "-m", "matrix_gui.simulation_owner_dispatch", normalized, str(Path(request).resolve())),
        "matrix-gui owner runtime",
    )


__all__ = ["owner_command"]
