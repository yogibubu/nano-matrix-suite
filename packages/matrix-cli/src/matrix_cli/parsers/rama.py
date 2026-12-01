"""RAMA reaction-path ensemble parser family."""

from __future__ import annotations

from pathlib import Path


def add_commands(sub, *, root: Path) -> None:
    rama = sub.add_parser(
        "rama",
        help="RAMA reaction-path ensemble contracts and handoffs",
    )
    rama_sub = rama.add_subparsers(dest="rama_command")
    validate = rama_sub.add_parser("validate", help="Validate and normalize a RAMA ensemble")
    validate.add_argument("input", type=Path)
    validate.add_argument("--output", type=Path)
    request = rama_sub.add_parser("sentinel-request", help="Build a SENTINEL request envelope")
    request.add_argument("input", type=Path); request.add_argument("points", type=Path); request.add_argument("output", type=Path)
    handoff = rama_sub.add_parser("cypher-handoff", help="Build a CYPHER handoff")
    handoff.add_argument("input", type=Path); handoff.add_argument("output", type=Path)
