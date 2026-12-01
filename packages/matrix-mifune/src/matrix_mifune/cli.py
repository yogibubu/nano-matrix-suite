"""Command-line entry point for executable MIFUNE workflows."""

from __future__ import annotations

import argparse
from importlib import import_module
import json
from pathlib import Path
from typing import Mapping

from .workflow import run_configured_dynamics


def build_parser(*, prog: str = "matrix-mifune") -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog=prog)
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run", help="Run MD, umbrella sampling, or metadynamics")
    run.add_argument("initial_state", type=Path)
    run.add_argument("output", type=Path)
    run.add_argument("--config", type=Path, required=True)
    run.add_argument(
        "--evaluator-factory",
        required=True,
        help="Python factory as module:callable; receives evaluator config",
    )
    run.add_argument("--checkpoint", type=Path)
    run.add_argument("--resume", action="store_true")
    return parser


def main(argv: list[str] | None = None, *, prog: str = "matrix-mifune") -> int:
    args = build_parser(prog=prog).parse_args(argv)
    config = json.loads(args.config.read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise ValueError("MIFUNE config must be an object")
    evaluator = _load_evaluator(args.evaluator_factory, config.get("evaluator", {}))
    result = run_configured_dynamics(
        args.initial_state,
        args.output,
        config,
        evaluator,
        checkpoint_path=args.checkpoint,
        resume=args.resume,
    )
    print(f"output: {result.output_path}")
    print(f"checkpoint: {result.checkpoint_path}")
    print(f"completed_steps: {result.completed_steps}")
    print(f"sampled_frames: {result.sampled_frames}")
    print(f"biased: {int(result.biased)}")
    return 0


def _load_evaluator(specification: str, config: object) -> object:
    module_name, separator, attribute = str(specification).partition(":")
    if not separator or not module_name or not attribute:
        raise ValueError("evaluator factory must have the form module:callable")
    factory = getattr(import_module(module_name), attribute)
    if not callable(factory):
        raise TypeError("evaluator factory is not callable")
    settings = config if isinstance(config, Mapping) else {}
    evaluator = factory(settings)
    if not callable(getattr(evaluator, "energy_gradient", None)):
        raise TypeError("evaluator factory did not return an analytic evaluator")
    return evaluator


if __name__ == "__main__":
    raise SystemExit(main())
