"""Reusable argparse builders shared by MATRIX command families."""

from __future__ import annotations

import argparse
from pathlib import Path

def _topology_worker_argument(value: str) -> int | str:
    normalized = str(value).strip().lower()
    if normalized == "auto":
        return "auto"
    try:
        count = int(normalized)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("expected 'auto' or a non-negative integer") from exc
    if count < 0:
        raise argparse.ArgumentTypeError("worker count cannot be negative")
    return count

def _add_preprocess_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--source-kind",
        choices=(
            "auto",
            "smiles",
            "xyz",
            "enriched_xyz",
            "gaussian",
            "fchk",
            "mol",
            "sdf",
            "mol2",
            "molpro",
            "mrcc",
            "orca",
        ),
        default="auto",
    )
    parser.add_argument("--symmetry-distance", type=float, default=1.0e-3)
    parser.add_argument("--symmetry-inertia", type=float, default=1.0e-3)
    parser.add_argument("--max-rotation-order", type=int, default=6)
    parser.add_argument(
        "--validate",
        action="store_true",
        help="Write #VALIDATION after ORACLE import and perception",
    )

def _add_external_driver_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("xyzin", type=Path)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument(
        "--driver-command",
        required=True,
        help="Command template using {request}, {response}, {run_dir} and {cycle}",
    )
    parser.add_argument("--engine-command", default="")
    parser.add_argument(
        "--backend",
        choices=(
            "gaussian",
            "g16",
            "gdv",
            "orca",
            "nwchem",
            "molpro",
            "mrcc",
            "cfour",
            "xtb",
            "pyscf",
            "et",
            "zaff",
        ),
        help="Optional LINK-owned electronic-structure or resident ZAFF backend",
    )
    parser.add_argument("--route", default="")
    parser.add_argument("--method", default="")
    parser.add_argument("--basis", default="")
    parser.add_argument("--charge", type=int, default=0)
    parser.add_argument("--multiplicity", type=int, default=1)
    parser.add_argument("--executable")
    parser.add_argument(
        "--force-field", type=Path, help="Compiled ZAFF artifact for --backend zaff"
    )
    parser.add_argument("--zaff-library", type=Path, help="ZAFF library directory or manifest")
    parser.add_argument("--extra-arg", action="append", default=[])
    parser.add_argument(
        "--calculator-profile",
        action="append",
        default=[],
        metavar="ID=BACKEND",
        help=(
            "Advertise an authorized LINK calculator profile to SENTINEL; repeatable. "
            "Route/method/basis settings are inherited from this command"
        ),
    )
    parser.add_argument(
        "--calculator-command",
        action="append",
        default=[],
        metavar="ID=COMMAND",
        help=(
            "Advertise an authorized LINK/SMITH calculator command; repeatable. "
            "COMMAND may use the normal engine-command placeholders"
        ),
    )
    parser.add_argument(
        "--variables",
        type=Path,
        help="JSON active-variable contract shared by LINK and SENTINEL",
    )
    parser.add_argument(
        "--coordinate",
        action="append",
        default=[],
        help="SONIC label/name/index; repeat for a reduced active contract",
    )
    parser.add_argument(
        "--initial-evaluation-owner",
        choices=("link", "driver"),
        default="link",
    )
    parser.add_argument(
        "--property",
        choices=("energy", "gradient", "hessian"),
        action="append",
        default=[],
        help="Property required at the initial point; repeat as needed",
    )
    parser.add_argument("--max-cycles", type=int, default=100)
    parser.add_argument("--batch-workers", type=int, default=1)
    parser.add_argument("--timeout", type=float)
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume from the atomic LINK checkpoint in --run-dir",
    )
    parser.add_argument(
        "--run-id",
        help="Stable run identifier; generated automatically for a new run",
    )
    parser.add_argument(
        "--retained-group",
        default="C1",
        help="Minimum point group retained by the complete PES exploration; default C1",
    )
    parser.add_argument(
        "--independent-candidates",
        action="store_true",
        help="Fast C1 geometry policy for independent genetic or Monte Carlo candidates",
    )

def _add_mock_sentinel_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("request", type=Path)
    parser.add_argument("response", type=Path)
    parser.add_argument(
        "--mode",
        choices=("scan-1d", "scan-2d", "partial", "batch"),
        default="scan-1d",
    )
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--driver-owned", action="store_true")

def _add_xh_stretch_arguments(
    parser: argparse.ArgumentParser,
    *,
    default_policy: str | None,
) -> None:
    parser.add_argument(
        "--xh-stretch-policy",
        choices=("symmetrize", "local-all", "local-selected"),
        default=default_policy,
        help="Control whether X-H stretches are symmetrized or kept as local modes",
    )
    parser.add_argument(
        "--local-xh-bond",
        action="append",
        default=[],
        metavar="I-J",
        help="One-based X-H bond to keep local; repeatable",
    )
    parser.add_argument(
        "--local-xh-class",
        choices=("XH", "XH2", "XH3"),
        action="append",
        default=[],
        help="Keep all X-H stretches of the selected local class unsymmetrized",
    )
