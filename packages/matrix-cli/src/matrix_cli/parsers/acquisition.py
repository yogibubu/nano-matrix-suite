"""Acquisition argument parsers for the MATRIX command suite."""

from __future__ import annotations

import argparse
from pathlib import Path

from ..parser_helpers import (
    _add_external_driver_arguments,
    _add_mock_sentinel_arguments,
    _add_preprocess_arguments,
)

def add_commands(sub, *, root: Path) -> None:
    link = sub.add_parser(
        "link",
        help="LINK coordinate realization and external-driver workflows",
    )
    link_sub = link.add_subparsers(dest="link_command")
    link._matrix_link_subparsers = link_sub
    link_preprocess = link_sub.add_parser("preprocess", help="Import a source into xyzin")
    _add_preprocess_arguments(link_preprocess)
    link_prepare = link_sub.add_parser("prepare", help="Write a prepared #LINK section")
    link_prepare.add_argument("xyzin", type=Path)
    link_prepare.add_argument("--run-dir", type=Path, required=True)
    link_prepare.add_argument("--engine-command", required=True)
    link_prepare.add_argument("--coordinate-model", choices=("gic", "cartesian"), default="gic")
    link_prepare.add_argument("--active-space", default="total_symmetric")
    link_prepare.add_argument("--max-steps", type=int, default=50)
    link_prepare.add_argument("--trust-radius", type=float, default=0.2)
    link_prepare.add_argument("--gradient-tolerance", type=float, default=1.0e-5)
    link_prepare.add_argument("--step-tolerance", type=float, default=1.0e-5)
    link_prepare.add_argument("--energy-tolerance", type=float, default=1.0e-8)
    link_prepare.add_argument("--energy-unit", default="hartree")
    link_prepare.add_argument("--gradient-unit", default="hartree/bohr")
    link_prepare.add_argument("--external-protocol", default="xyz-energy-gradient-v1")
    link_status = link_sub.add_parser("status", help="Summarize #LINK state")
    link_status.add_argument("xyzin", type=Path)
    link_driver_run = link_sub.add_parser(
        "driver-run",
        help="Run LINK with an external program selecting the next SONIC point",
    )
    _add_external_driver_arguments(link_driver_run)
    link_mock_sentinel = link_sub.add_parser(
        "mock-sentinel",
        help="Run the deterministic non-genetic SENTINEL protocol mock",
    )
    _add_mock_sentinel_arguments(link_mock_sentinel)
    link_typed_onic = link_sub.add_parser(
        "typed-onic",
        add_help=False,
        help="Run LINK directly from a self-contained typed-ONIC artifact",
    )
    link_typed_onic.add_argument(
        "arguments",
        nargs=argparse.REMAINDER,
        help="xyzin artifact and arguments accepted by link optimize",
    )
    sentinel = sub.add_parser(
        "sentinel",
        help="SENTINEL sequential, genetic, and Monte Carlo PES sampling",
    )
    sentinel_sub = sentinel.add_subparsers(dest="sentinel_command")
    sentinel_run = sentinel_sub.add_parser(
        "run",
        help="Run one LINK-SENTINEL v1 sampling-strategy cycle",
    )
    sentinel_run.add_argument("request", type=Path)
    sentinel_run.add_argument("response", type=Path)
    sentinel_run.add_argument("--config", type=Path, required=True)
    sentinel_run.add_argument("--state-dir", type=Path)
    sentinel_run.add_argument("--calculator-id", default="link-default")
    babel = sub.add_parser("babel", help="Compatibility alias for ORACLE preprocessing")
    babel_sub = babel.add_subparsers(dest="babel_command")
    preprocess = babel_sub.add_parser("preprocess", help="Import a source into xyzin")
    _add_preprocess_arguments(preprocess)
