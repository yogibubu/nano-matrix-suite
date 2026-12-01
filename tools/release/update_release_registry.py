#!/usr/bin/env python3
"""Register a cryptographically verified PASS release-gate report."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

try:
    from .release_registry import register_qualified_report
except ImportError:
    from release_registry import register_qualified_report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument(
        "--registry",
        type=Path,
        default=Path.home() / ".config/matrix/release-index.json",
    )
    arguments = parser.parse_args()
    payload = register_qualified_report(arguments.report, arguments.registry)
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
