"""Compatibility launcher for the source-tree MATRIX command dispatcher."""

from __future__ import annotations

from tools.matrix_run import main


if __name__ == "__main__":
    raise SystemExit(main())
