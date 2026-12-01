"""Fragments argument parsers for the MATRIX command suite."""

from __future__ import annotations

from pathlib import Path

def add_commands(sub, *, root: Path) -> None:
    lcb25 = sub.add_parser("lcb25", help="Manage the local MATRIX LCB25 geometry cache")
    lcb25_sub = lcb25.add_subparsers(dest="lcb25_command")
    fetch = lcb25_sub.add_parser("fetch", help="Download/extract LCB25 geometries once")
    fetch.add_argument("--root", type=Path, default=root / "data" / "lcb25")
    fetch.add_argument("--dataset", action="append", help="PCS2, SE or HPCS2; repeatable")
    fetch.add_argument("--force", action="store_true")
    lcb25_list = lcb25_sub.add_parser(
        "list", help="List geometries from the manifest-managed local cache"
    )
    lcb25_list.add_argument("--root", type=Path, default=root / "data" / "lcb25")
    lcb25_list.add_argument("--dataset", choices=("PCS2", "SE", "HPCS2"), default="PCS2")
    lcb25_list.add_argument("--json", action="store_true")
    lcb25_resolve = lcb25_sub.add_parser(
        "resolve", help="Resolve one unique cached geometry by molecule name"
    )
    lcb25_resolve.add_argument("identifier")
    lcb25_resolve.add_argument("--root", type=Path, default=root / "data" / "lcb25")
    lcb25_resolve.add_argument("--dataset", choices=("PCS2", "SE", "HPCS2"), default="PCS2")
    fragments = sub.add_parser("fragments", help="Manage topology-backed fragment workflows")
    fragments_sub = fragments.add_subparsers(dest="fragments_command")
    plan = fragments_sub.add_parser("plan", help="Write the initial #FRAGMENTS section")
    plan.add_argument("xyzin", type=Path)
    fragments_build = fragments_sub.add_parser("build", help="Build concrete #FRAGMENTS")
    fragments_build.add_argument("xyzin", type=Path)
    fragments_state = fragments_sub.add_parser(
        "set-state",
        help="Set fragment charge and multiplicity in the shared #FRAGMENTS contract",
    )
    fragments_state.add_argument("xyzin", type=Path)
    fragments_state.add_argument(
        "state",
        nargs="+",
        metavar="ID:CHARGE:MULTIPLICITY",
        help="Electronic state, for example F001:0:1",
    )
    centers = fragments_sub.add_parser(
        "centers",
        help="Build virtual bond/ring interaction centers for GICForge",
    )
    centers.add_argument("xyzin", type=Path)
    fragments_assemble = fragments_sub.add_parser(
        "assemble-overlap",
        help="Assemble an Avogadro-ready geometry from overlapping LCB25 fragments",
    )
    fragments_assemble.add_argument("smiles", help="Target SMILES connectivity")
    fragments_assemble.add_argument("output", type=Path)
    fragments_assemble.add_argument(
        "--fragment",
        type=Path,
        action="append",
        help="LCB25 XYZ fragment; repeatable",
    )
    fragments_assemble.add_argument(
        "--lcb25-fragment",
        action="append",
        help="Molecule name in the managed LCB25 cache; repeatable",
    )
    fragments_assemble.add_argument(
        "--lcb25-root",
        type=Path,
        default=root / "data" / "lcb25",
        help="Manifest-managed LCB25 cache root",
    )
    fragments_assemble.add_argument(
        "--lcb25-dataset",
        choices=("PCS2", "SE", "HPCS2"),
        default="PCS2",
    )
    fragments_assemble.add_argument("--manifest", type=Path)
    fragments_assemble.add_argument("--max-fragment-atoms", type=int, default=20)
    fragments_assemble.add_argument("--min-overlap-atoms", type=int, default=3)
    fragments_assemble.add_argument("--beam-width", type=int, default=64)
    fragments_assemble.add_argument(
        "--workers",
        type=int,
        help="Parallel fragment readers/matchers (default: available CPUs)",
    )
    fragments_assemble.add_argument("--pose-max-iterations", type=int, default=50)
    fragments_assemble.add_argument("--pose-tolerance", type=float, default=1.0e-5)
    fragments_assemble.add_argument("--max-overlap-rmsd", type=float, default=0.35)
    fragments_assemble.add_argument("--strict-quality", action="store_true")
    fragments_assemble.add_argument(
        "--extract-common-subgraphs",
        action="store_true",
        help=(
            "Use a maximum common heavy-atom subgraph when a complete source "
            "molecule does not match the target"
        ),
    )
    fragments_assemble.add_argument(
        "--embed-assembly-section",
        action="store_true",
        help="Append #ASSEMBLY metadata to XYZ instead of writing strict XYZ only",
    )
    fragments_assemble.add_argument("--no-relax", action="store_true")
