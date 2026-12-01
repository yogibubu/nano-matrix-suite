"""Smith argument parsers for the MATRIX command suite."""

from __future__ import annotations

import argparse
import math
from pathlib import Path

from ..parser_helpers import (
    _add_xh_stretch_arguments,
    _topology_worker_argument,
)


def _onic_orientation(value: str) -> str:
    """Map the public ESALC name onto the frozen SONIC artifact identifier."""

    normalized = str(value).strip().upper()
    if normalized == "ESALC":
        return "SONIC"
    if normalized in {"TONIC", "CONIC", "SONIC"}:
        return normalized
    raise argparse.ArgumentTypeError("expected TONIC, CONIC, or ESALC")


def _motion_source(value: str) -> str:
    """Accept ESALC UI names while retaining stable motion-manifest values."""

    normalized = str(value).strip().lower()
    aliases = {"esalc": "sonic", "normal-esalc": "normal-sonic"}
    normalized = aliases.get(normalized, normalized)
    if normalized in {"sonic", "normal-cartesian", "normal-sonic"}:
        return normalized
    raise argparse.ArgumentTypeError(
        "expected esalc, normal-cartesian, or normal-esalc"
    )

def add_commands(sub, *, root: Path) -> None:
    gicforge = sub.add_parser(
        "gicforge",
        aliases=("smith", "SMITH"),
        help="Plan or build SMITH ESALC coordinate sections",
    )
    gicforge_sub = gicforge.add_subparsers(dest="gicforge_command")
    gic_plan = gicforge_sub.add_parser("plan", help="Write planned #GIC/#SYCART sections")
    gic_plan.add_argument("xyzin", type=Path)
    gic_plan.add_argument("--symmetrize", action="store_true")
    gic_plan.add_argument("--sycart", action="store_true")
    gic_plan.add_argument(
        "--fragment-mode",
        choices=("special-coordinates", "pseudo-bonds", "none"),
        default="special-coordinates",
        help="How SMITH should handle prebuilt molecular fragments",
    )
    _add_xh_stretch_arguments(gic_plan, default_policy=None)
    gic_build = gicforge_sub.add_parser("build", help="Build frozen #GIC/#SYCART sections")
    gic_build.add_argument("xyzin", type=Path)
    gic_build.add_argument("--symmetrize", action="store_true")
    gic_build.add_argument("--sycart", action="store_true")
    gic_build.add_argument(
        "--oracle-contract",
        action="store_true",
        help=(
            "Consume the frozen ORACLE-owned ONIC primitive contract; fail if it is "
            "missing or inconsistent"
        ),
    )
    gic_build.add_argument(
        "--onic-orientation",
        type=_onic_orientation,
        default="SONIC",
        metavar="TONIC|CONIC|ESALC",
        help="Orient the common ONIC chart for general, exploration, or exploitation use",
    )
    gic_build.add_argument(
        "--stationary-point",
        choices=("minimum", "transition-state"),
        default="minimum",
        help=(
            "Execute the minimum chart or the frozen ORACLE single-geometry "
            "transition-state prescription"
        ),
    )
    gic_build.add_argument(
        "--symmetry-group",
        help="Use a certified subgroup such as C1, Cs, Ci, C2, C3, Cnv or Cnh",
    )
    gic_build.add_argument(
        "--local-salc",
        action="store_true",
        help="Build deterministic center/ring local-pseudosymmetry SALCs (A1 first)",
    )
    gic_build.add_argument(
        "--xy3-torsions",
        action="store_true",
        help=(
            "Use normalized collective XY3 rotor ESALCs; local C3v bending "
            "SALCs retain the differential branch modes"
        ),
    )
    gic_build.add_argument(
        "--xy2-torsions",
        action="store_true",
        help=(
            "Use normalized collective XY2 rotor ESALCs for acyclic centers; "
            "local bending/out-of-plane coordinates retain branch modes"
        ),
    )
    gic_build.add_argument("--local-zeff-tolerance", type=float, default=5.0e-4)
    gic_build.add_argument("--local-distance-tolerance", type=float, default=1.0e-3)
    gic_build.add_argument("--local-template-rms-threshold", type=float, default=0.12)
    gic_build.add_argument("--local-template-margin", type=float, default=0.02)
    gic_build.add_argument("--local-angle-class-tolerance", type=float, default=0.02)
    gic_build.add_argument(
        "--fragment-mode",
        choices=("special-coordinates", "pseudo-bonds", "none"),
        help="Override the planned fragment handling mode",
    )
    _add_xh_stretch_arguments(gic_build, default_policy=None)
    gic_build.add_argument(
        "--no-diagnostics",
        action="store_true",
        help="Do not write the default human-readable ESALC report and Cartesian motions",
    )
    gic_build.add_argument("--diagnostics-dir", type=Path)
    standalone = gicforge_sub.add_parser(
        "standalone",
        help="Build from one SMITH extended-XYZ input containing geometry and directives",
    )
    standalone.add_argument("input", type=Path)
    standalone.add_argument("output", type=Path, nargs="?")
    standalone.add_argument("--no-diagnostics", action="store_true")
    standalone.add_argument("--diagnostics-dir", type=Path)
    bmatrix = gicforge_sub.add_parser("bmatrix", help="Evaluate the frozen GIC B matrix")
    bmatrix.add_argument("xyzin", type=Path)
    bmatrix.add_argument("output", type=Path, nargs="?")
    report = gicforge_sub.add_parser("report", help="Write a readable frozen-GIC report")
    report.add_argument("xyzin", type=Path)
    report.add_argument("output", type=Path, nargs="?")
    motions = gicforge_sub.add_parser(
        "motions",
        help="Write per-ESALC -Delta/reference/+Delta Cartesian trajectories and vectors",
    )
    motions.add_argument("xyzin", type=Path)
    motions.add_argument("output_directory", type=Path, nargs="?")
    motions.add_argument("--distance-step", type=float, default=0.05, metavar="ANGSTROM")
    motions.add_argument(
        "--angle-step-degrees",
        type=float,
        default=5.0,
        metavar="DEGREES",
    )
    motions.add_argument(
        "--ring-step-degrees",
        type=float,
        default=math.degrees(0.10),
        metavar="DEGREES",
    )
    motions.add_argument(
        "--metric",
        choices=("euclidean", "mass-weighted"),
        default="euclidean",
        help="Cartesian minimum-norm metric used for the frozen-B right inverse",
    )
    motions.add_argument(
        "--mass-source",
        choices=("auto", "average", "default-isotope", "hessian", "isotopologue"),
        default="auto",
        help="Mass provenance for the mass-weighted right inverse",
    )
    motions.add_argument(
        "--isotopologue-label",
        help="Label in #ISOTOPOLOGUES (used with isotopologue or auto mass source)",
    )
    motions.add_argument(
        "--max-atom-displacement",
        type=float,
        default=0.10,
        metavar="ANGSTROM",
        help="Safety cap for the generated mathematical displacement",
    )
    motions.add_argument(
        "--topology-workers",
        type=_topology_worker_argument,
        default="auto",
        metavar="AUTO|N",
        help=(
            "Processes for independent ORACLE topology checks; auto adapts to the task, "
            "0 uses all available processors (default: auto)"
        ),
    )
    motions.add_argument(
        "--no-topology-cache",
        action="store_true",
        help="Ignore and do not update the restartable ORACLE-perception cache",
    )
    view_motions = gicforge_sub.add_parser(
        "view",
        help="Open the interactive ESALC and normal-mode motion viewer",
    )
    view_motions.add_argument("xyzin", type=Path)
    view_motions.add_argument(
        "--source",
        type=_motion_source,
        default="sonic",
        metavar="ESALC|NORMAL-CARTESIAN|NORMAL-ESALC",
    )
    view_motions.add_argument("--sonic-hessian", type=Path)
    salc_snapshot = gicforge_sub.add_parser(
        "salc-snapshot",
        help="Write a compact SALC coefficient snapshot for a frozen #GIC section",
    )
    salc_snapshot.add_argument("xyzin", type=Path)
    salc_snapshot.add_argument("output", type=Path)
    corpus = gicforge_sub.add_parser(
        "corpus",
        help="List or summarize the demanding GIC regression corpus",
    )
    corpus.add_argument("--root", type=Path, help="Override the GIC corpus root directory")
    corpus.add_argument(
        "--suffix",
        action="append",
        help="Filter by suffix, for example .inp or fchk",
    )
    corpus.add_argument("--limit", type=int, help="Limit listed records")
    corpus.add_argument(
        "--format",
        choices=("summary", "paths", "json"),
        default="summary",
        help="Output format",
    )
    corpus_audit = gicforge_sub.add_parser(
        "corpus-audit",
        help="Audit geometry imports for the GIC regression corpus",
    )
    corpus_audit.add_argument("--root", type=Path, help="Override the GIC corpus root directory")
    corpus_audit.add_argument(
        "--suffix",
        action="append",
        help="Filter by suffix; defaults to geometry inputs",
    )
    corpus_audit.add_argument("--limit", type=int, help="Limit audited or listed records")
    corpus_audit.add_argument(
        "--format",
        choices=("summary", "failures", "json"),
        default="summary",
        help="Output format",
    )
    corpus_audit.add_argument(
        "--status",
        choices=("all", "pass", "fail"),
        default="all",
        help="Entry status filter for JSON output",
    )
    fortran_audit = gicforge_sub.add_parser(
        "fortran-audit",
        help="Compare MATRIX/SMITH GIC/B rows against the vendored Fortran reference",
    )
    fortran_audit.add_argument("--root", type=Path, help="Override the GIC corpus root directory")
    fortran_audit.add_argument("--workdir", type=Path, help="Keep audit work directories here")
    fortran_audit.add_argument(
        "--molecule",
        action="append",
        help="Corpus-relative molecule path to audit; repeatable",
    )
    fortran_audit.add_argument("--limit", type=int)
    fortran_audit.add_argument("--tolerance", type=float, default=2.0e-8)
    fortran_audit.add_argument(
        "--format",
        choices=("summary", "cases", "failures", "json"),
        default="summary",
    )
    gaussian_input = gicforge_sub.add_parser(
        "gaussian-input",
        help="Write Gaussian input from validated #GIC state",
    )
    gaussian_input.add_argument("xyzin", type=Path)
    gaussian_input.add_argument("output", type=Path)
    gaussian_input.add_argument("--route", default="#p hf/sto-3g opt=readallgic")
    gaussian_input.add_argument("--title")
    gaussian_input.add_argument("--charge", type=int)
    gaussian_input.add_argument("--multiplicity", type=int)
    gaussian_input.add_argument(
        "--packaged-basis",
        help="Embed a versioned MATRIX basis (for example 3F12-) before the GIC block",
    )
    gaussian_input.add_argument(
        "--g16",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Explicitly use the commercial Gaussian 16 compatibility export profile",
    )
