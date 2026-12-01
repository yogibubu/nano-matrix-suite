"""RAMA command dispatch."""

from __future__ import annotations

import argparse
from pathlib import Path

from ..command_helpers import UNHANDLED


def dispatch(args: argparse.Namespace, parser: argparse.ArgumentParser, root: Path):
    if args.command == "rama" and args.rama_command in {"validate", "sentinel-request", "cypher-handoff"}:
        from matrix_rama.cli import main as rama_main

        command = [str(args.rama_command), str(args.input)]
        if args.rama_command == "sentinel-request":
            command.extend((str(args.points), str(args.output)))
        elif args.rama_command == "cypher-handoff":
            command.append(str(args.output))
        elif args.output is not None:
            command.extend(("--output", str(args.output)))
        return rama_main(command)
    return UNHANDLED
