"""Runtime dispatch entry point kept outside the presentation modules."""

from __future__ import annotations

from pathlib import Path


def run_owner(owner: str, request: Path | str) -> Path:
    normalized = str(owner).strip().casefold()
    if normalized == "mifune":
        from ..owner_engines.owner_bridge import run_mifune_bridge

        return run_mifune_bridge(request)
    if normalized == "sentinel":
        from ..owner_engines.owner_bridge import run_sentinel_bridge

        return run_sentinel_bridge(request)
    raise ValueError(f"unsupported scientific owner: {owner}")


__all__ = ["run_owner"]
