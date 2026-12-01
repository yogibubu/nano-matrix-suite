"""Stable scientific-owner dispatch boundary for Keymaker."""

from __future__ import annotations

from pathlib import Path
import argparse

from .keymaker_runtime.dispatch import run_owner


def run_mifune_bridge(request: Path | str) -> Path:
    """Load the MIFUNE owner only when selected."""
    return run_owner("mifune", request)


def run_sentinel_bridge(request: Path | str) -> Path:
    """Load the SENTINEL owner only when selected."""
    return run_owner("sentinel", request)


def run_owner_bridge(owner: str, request: Path | str) -> Path:
    normalized = str(owner).strip().casefold()
    if normalized == "sentinel":
        return run_owner("sentinel", request)
    if normalized == "mifune":
        return run_owner("mifune", request)
    raise ValueError(f"unsupported scientific owner: {owner}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="KEYMAKER scientific-owner dispatcher")
    parser.add_argument("owner", choices=("sentinel", "mifune"))
    parser.add_argument("request", type=Path)
    args = parser.parse_args(argv)
    print(f"output: {run_owner_bridge(args.owner, args.request)}", flush=True)
    return 0


__all__ = ["main", "run_owner_bridge", "run_mifune_bridge", "run_sentinel_bridge"]


if __name__ == "__main__":
    raise SystemExit(main())
