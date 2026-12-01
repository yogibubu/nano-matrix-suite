"""Argument-parser construction for the installed MATRIX command suite."""

from __future__ import annotations

import argparse
from pathlib import Path

from .bootstrap import find_repo_root
from .parser_helpers import (
    _add_external_driver_arguments,
    _add_preprocess_arguments,
)
from .parsers import PARSER_BUILDERS


def build_parser(
    *,
    repo_root: Path | None = None,
    prog: str = "matrix",
) -> argparse.ArgumentParser:
    root = find_repo_root() if repo_root is None else Path(repo_root)
    parser = argparse.ArgumentParser(prog=prog, description="MATRIX workflow CLI")
    sub = parser.add_subparsers(dest="command")
    for add_commands in PARSER_BUILDERS:
        add_commands(sub, root=root)
    bane = sub.add_parser("bane", help="BANE activated, barrierless and network kinetics")
    branches = bane.add_subparsers(dest="branch", required=True)
    for key, description in (("A", "Activated reactions"),
                             ("B", "Barrierless capture"),
                             ("N", "Reaction networks")):
        branch = branches.add_parser(key, aliases=[key.lower()], help=description)
        branch.add_argument("request", type=Path)
        branch.add_argument("output", type=Path)
    return parser


__all__ = [
    "_add_external_driver_arguments",
    "_add_preprocess_arguments",
    "build_parser",
]
