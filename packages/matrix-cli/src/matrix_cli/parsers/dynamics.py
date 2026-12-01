"""MIFUNE dynamics argument parsers."""

from __future__ import annotations

from pathlib import Path


def add_commands(sub, *, root: Path) -> None:
    del root
    dynamics = sub.add_parser(
        "dynamics",
        help="MIFUNE MD, umbrella sampling, and metadynamics",
    )
    dynamics_sub = dynamics.add_subparsers(dest="dynamics_command")
    run = dynamics_sub.add_parser(
        "run",
        help="Run a restartable MIFUNE trajectory from a JSON contract",
    )
    run.add_argument("initial_state", type=Path)
    run.add_argument("output", type=Path)
    run.add_argument("--config", type=Path, required=True)
    run.add_argument("--evaluator-factory", required=True)
    run.add_argument("--checkpoint", type=Path)
    run.add_argument("--resume", action="store_true")
