"""MIFUNE dynamics command dispatch."""

from __future__ import annotations

import argparse
from pathlib import Path

from ..command_helpers import UNHANDLED


def dispatch(args: argparse.Namespace, parser: argparse.ArgumentParser, root: Path):
    del parser, root
    if args.command != "dynamics" or args.dynamics_command != "run":
        return UNHANDLED
    from matrix_mifune.cli import main

    command = [
        "run",
        str(args.initial_state),
        str(args.output),
        "--config",
        str(args.config),
        "--evaluator-factory",
        str(args.evaluator_factory),
    ]
    if args.checkpoint is not None:
        command.extend(("--checkpoint", str(args.checkpoint)))
    if args.resume:
        command.append("--resume")
    return main(command, prog="matrix dynamics")
