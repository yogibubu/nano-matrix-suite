from __future__ import annotations

import argparse
from pathlib import Path

from .driver import run_protocol_cycle


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run one SENTINEL sampling cycle")
    parser.add_argument("request", type=Path)
    parser.add_argument("response", type=Path)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--state-dir", type=Path)
    parser.add_argument("--calculator-id", default="link-default")
    args = parser.parse_args(argv)
    run_protocol_cycle(
        args.request,
        args.response,
        args.config,
        state_dir=args.state_dir,
        calculator_id=args.calculator_id,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
