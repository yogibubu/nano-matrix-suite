"""LINK argument parsers for the MATRIX command suite."""

from __future__ import annotations

import argparse
from pathlib import Path


def add_commands(sub, *, root: Path) -> None:
    link_sub = sub.choices["link"]._matrix_link_subparsers
    continuation = link_sub.add_parser("scan-continuation",
        help="Prepare a general relaxed-scan restart with the accepted BFGS state")
    continuation.add_argument("request", type=Path)
    continuation.add_argument("--output", type=Path, required=True)
    bdpcs3 = link_sub.add_parser(
        "bdpcs3",
        help="Apply HBF1 bond corrections and weighted IS1 reconstruction to a DPCS3 XYZ",
    )
    bdpcs3.add_argument("xyz", type=Path)
    bdpcs3.add_argument("--out", type=Path, required=True, help="Corrected XYZ in angstrom")
    link_scan_prepare = link_sub.add_parser(
        "scan-prepare",
        help="Prepare LINK displaced geometries for external point calculations",
    )
    link_scan_prepare.add_argument("xyzin", type=Path)
    link_scan_prepare.add_argument("--run-dir", type=Path, required=True)
    link_scan_prepare.add_argument("--engine-command", default="")
    link_scan_prepare.add_argument(
        "--coordinate-kind",
        choices=("sonic", "normal-mode", "cartesian"),
        default="sonic",
    )
    link_scan_prepare.add_argument(
        "--coordinate",
        required=True,
        help="GIC label/name/index, normal-mode index, or comma-separated Cartesian vector",
    )
    link_scan_prepare.add_argument("--step", type=float, default=0.01)
    link_scan_prepare.add_argument("--points-each-side", type=int, default=1)
    link_scan_prepare.add_argument(
        "--retained-group",
        default="C1",
        help="Minimum point group retained by every PES point; default C1",
    )
    link_scan_prepare.add_argument(
        "--displacement",
        type=float,
        action="append",
        default=[],
        help="Explicit displacement value; repeat to override symmetric step grid",
    )
    link_scan_prepare.add_argument(
        "--external-protocol",
        default="xyz-energy-gradient-json-v1",
    )
    link_scan_run = link_sub.add_parser(
        "scan-run",
        help="Run a prepared LINK external scan command and collect JSON point results",
    )
    link_scan_run.add_argument("xyzin", type=Path)
    link_scan_run.add_argument("--run-dir", type=Path, required=True)
    link_scan_run.add_argument("--engine-command", default="")
    link_scan_run.add_argument(
        "--backend",
        choices=(
            "gaussian",
            "g16",
            "gdv",
            "junchs-gdv",
            "junchs-cfour",
            "junchs-molpro",
            "l2-mp2-g16",
            "l2-molpro",
            "pl2-orca",
            "pl2-mp2-orca",
            "pl2-f12-orca",
            "pl2-f12-molpro",
            "fast-molpro",
            "pl2-lite-f12-molpro",
            "pl2-lite-mp2-molpro",
            "pl2-lite-db-molpro",
            "l2-lite-db-molpro",
            "l2-lite-f12-molpro",
            "l2f12-lite-hybrid-molpro",
            "pl2f12-lite-hybrid-molpro",
            "pl2f12-may-lite-molpro",
            "pfpa-lite-molpro",
            "l2fpa-lite-molpro",
            "l2fpa-molpro",
            "cheap-lite-molpro",
            "sherrill-tq-dz-cv-molpro",
            "orca",
            "nwchem",
            "molpro",
            "mrcc",
            "pcs2-orca",
            "pcs2-mrcc",
            "pcs2-molpro",
            "l2f12-may-molpro",
            "l2f12-may-lite-molpro",
            "ppcs2-molpro",
            "ppcs2-mrcc",
            "ppcs2-orca",
            "cfour",
            "xtb",
            "matrix-gfn2",
            "gfnff",
            "pyscf",
            "pyfock",
            "et",
            "zaff",
        ),
        help="Use a built-in MATRIX QM or resident ZAFF adapter instead of --engine-command",
    )
    link_scan_run.add_argument("--route", default="")
    link_scan_run.add_argument("--method", default="")
    link_scan_run.add_argument("--basis", default="")
    link_scan_run.add_argument(
        "--basis-file",
        type=Path,
        help="Gaussian94 basis appended to Gaussian-compatible point inputs",
    )
    link_scan_run.add_argument("--charge", type=int, default=0)
    link_scan_run.add_argument("--multiplicity", type=int, default=1)
    link_scan_run.add_argument("--electronic-state", type=int, default=0)
    link_scan_run.add_argument("--excited-states", type=int)
    link_scan_run.add_argument("--state-spin", choices=("singlet", "triplet"), default="singlet")
    link_scan_run.add_argument("--freeze-core", action="store_true")
    link_scan_run.add_argument(
        "--gradient-mode",
        choices=("analytic", "hybrid", "numerical", "cartesian-numerical", "energy"),
        default="analytic",
    )
    link_scan_run.add_argument("--numerical-gradient-step-bohr", type=float, default=1.0e-3)
    link_scan_run.add_argument(
        "--numerical-gradient-stencil", choices=("central", "forward"), default="forward"
    )
    link_scan_run.add_argument("--backend-workers", type=int, default=1)
    link_scan_run.add_argument("--backend-memory-gb", type=int)
    link_scan_run.add_argument("--executable")
    link_scan_run.add_argument("--backend-launcher-json", default="")
    link_scan_run.add_argument(
        "--force-field", type=Path, help="Compiled ARCHITECT model for GFN-FF or ZAFF"
    )
    link_scan_run.add_argument(
        "--zaff-library", type=Path, help="ZAFF library directory or manifest"
    )
    link_scan_run.add_argument("--extra-arg", action="append", default=[])
    link_scan_run.add_argument(
        "--coordinate-kind",
        choices=("sonic", "normal-mode", "cartesian"),
        default="sonic",
    )
    link_scan_run.add_argument("--coordinate", required=True)
    link_scan_run.add_argument("--step", type=float, default=0.01)
    link_scan_run.add_argument("--points-each-side", type=int, default=1)
    link_scan_run.add_argument(
        "--reuse-center-state",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Evaluate the zero-displacement point first and reuse its accepted "
            "electronic state for every displaced point (default: enabled)"
        ),
    )
    link_scan_run.add_argument(
        "--retained-group",
        default="C1",
        help="Minimum point group retained by every PES point; default C1",
    )
    link_scan_run.add_argument("--timeout", type=float)
    link_hessian_run = link_sub.add_parser(
        "hessian-run",
        help="Acquire a symmetry-reduced SONIC Hessian from energies or Cartesian gradients",
    )
    link_hessian_run.add_argument("xyzin", type=Path)
    link_hessian_run.add_argument("--run-dir", type=Path, required=True)
    link_hessian_run.add_argument(
        "--backend",
        required=True,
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
            "matrix-gfn2",
            "gfnff",
            "pyscf",
            "pyfock",
            "et",
            "zaff",
        ),
    )
    link_hessian_run.add_argument("--route", default="")
    link_hessian_run.add_argument("--method", default="")
    link_hessian_run.add_argument("--basis", default="")
    link_hessian_run.add_argument("--basis-file", type=Path)
    link_hessian_run.add_argument("--charge", type=int, default=0)
    link_hessian_run.add_argument("--multiplicity", type=int, default=1)
    link_hessian_run.add_argument("--electronic-state", type=int, default=0)
    link_hessian_run.add_argument("--excited-states", type=int)
    link_hessian_run.add_argument("--state-spin", choices=("singlet", "triplet"), default="singlet")
    link_hessian_run.add_argument("--freeze-core", action="store_true")
    link_hessian_run.add_argument("--executable")
    link_hessian_run.add_argument("--backend-launcher-json", default="")
    link_hessian_run.add_argument(
        "--force-field", type=Path, help="Compiled ARCHITECT model for GFN-FF or ZAFF"
    )
    link_hessian_run.add_argument("--zaff-library", type=Path)
    link_hessian_run.add_argument("--extra-arg", action="append", default=[])
    link_hessian_run.add_argument("--backend-workers", type=int, default=1)
    link_hessian_run.add_argument("--parallel-workers", type=int, default=1)
    link_hessian_run.add_argument(
        "--sycart-step-bohr", type=float, default=1.0e-3,
        help="Frozen SYCART displacement in bohr",
    )
    link_hessian_run.add_argument(
        "--sycart-sign-symmetric", type=int, action="append", default=[],
        metavar="INDEX",
        help="Explicit active SYCART column with odd gradient parity; repeatable",
    )
    link_hessian_run.add_argument("--backend-memory-gb", type=int)
    link_hessian_run.add_argument("--timeout", type=float)
    link_hessian_run.add_argument(
        "--property-source",
        choices=("energy", "cartesian-gradient"),
        default="energy",
    )
    link_hessian_run.add_argument("--stretch-step-angstrom", type=float, default=0.01)
    link_hessian_run.add_argument("--angular-step-radian", type=float, default=0.01)
    link_hessian_run.add_argument("--mixed-stencil", choices=("one-sided",), default="one-sided")
    link_hessian_run.add_argument(
        "--include-mixed",
        action="store_true",
        help=(
            "Acquire off-diagonal normal-mode curvatures as a diagnostic; "
            "the default normal-mode force field is diagonal (concordant modes)"
        ),
    )
    link_hessian_run.add_argument(
        "--displacement-basis",
        choices=("sonic", "sycart", "normal-modes"),
        default="sonic",
        help="Finite-difference basis: immutable SYCART, frozen SONIC internals, or stored lower-level normal modes",
    )
    link_hessian_run.add_argument(
        "--normal-mode-step-sqrt-amu-bohr",
        type=float,
        default=0.10,
        help="Normal-mode Q step in sqrt(amu)*bohr when --displacement-basis=normal-modes",
    )
    link_hessian_run.add_argument(
        "--adaptive-normal-mode-steps",
        action="store_true",
        help=(
            "Choose each normal-mode displacement from the stored lower-level "
            "harmonic curvature instead of using one fixed Q step"
        ),
    )
    link_hessian_run.add_argument(
        "--normal-mode-curvature-floor",
        type=float,
        default=0.005,
        help=(
            "Positive curvature floor in hartree/(sqrt(amu)*bohr)^2 used by "
            "adaptive normal-mode displacements"
        ),
    )
    link_optimize = link_sub.add_parser(
        "optimize-input",
        help="Run an optimization from a Gaussian-like Cartesian or SMILES input",
    )
    link_optimize.add_argument("input", type=Path)
    link_optimize.add_argument("--run-dir", type=Path, required=True)
    link_optimize.add_argument(
        "--bdpcs3", action="store_true", help="Apply HBF1/weighted IS1 after DPCS3 converges",
    )
    link_optimize_run = link_sub.add_parser(
        "optimize",
        help="Run the LINK information-efficient geometry optimizer",
    )
    link_optimize_run.add_argument("xyzin", type=Path)
    link_optimize_run.add_argument("--run-dir", type=Path, required=True)
    link_optimize_run.add_argument(
        "--bdpcs3", action="store_true", help="Apply HBF1/weighted IS1 after DPCS3 converges",
    )
    link_optimize_run.add_argument(
        "--alpb-solvent",
        help="Use native self-consistent GFN2-ALPB implicit solvation",
    )
    link_optimize_run.add_argument(
        "--optimized-xyzin",
        type=Path,
        help="Write the final LINK geometry to a new enriched XYZ project",
    )
    geometry_correction = link_optimize_run.add_mutually_exclusive_group()
    geometry_correction.add_argument(
        "--geometry-correction", action="store_true",
        help="Apply the bundled NEO xTB ensemble after a converged gas-phase MATRIX-GFN2 minimum",
    )
    geometry_correction.add_argument(
        "--geometry-correction-model", type=Path,
        help="Apply a NEO ensemble from a directory with manifest.json after a converged gas-phase MATRIX-GFN2 minimum",
    )
    geometry_correction.add_argument(
        "--no-geometry-correction", action="store_true",
        help="Keep only the uncorrected geometry (the default)",
    )
    link_optimize_run.add_argument(
        "--background", action="store_true", help="Detach the complete LINK run and return its PID"
    )
    link_optimize_run.add_argument("--engine-command", default="")
    link_optimize_run.add_argument(
        "--canonical-qm-request",
        type=Path,
        help=(
            "Versioned canonical QM request shared with KEYMAKER; method, basis, "
            "reference and backend are resolved fail-closed from packaged manifests"
        ),
    )
    link_optimize_run.add_argument(
        "--canonical-qm-run-sha256",
        default="",
        help="Expected resolved-run hash preflighted by KEYMAKER",
    )
    link_optimize_run.add_argument(
        "--composite-protocol-id",
        default="",
        help="Expected immutable composite protocol identifier preflighted by KeyMaker",
    )
    link_optimize_run.add_argument(
        "--composite-protocol-sha256",
        default="",
        help="Expected packaged composite protocol hash preflighted by KeyMaker",
    )
    link_optimize_run.add_argument(
        "--allow-uncertified-validation",
        action="store_true",
        help="Execute a documented candidate only when the request also declares validation_mode",
    )
    link_optimize_run.add_argument(
        "--backend",
        choices=(
            "gaussian",
            "g16",
            "gdv",
            "junchs-gdv",
            "junchs-cfour",
            "junchs-molpro",
            "l2-mp2-g16",
            "l2-molpro",
            "pl2-orca",
            "pl2-mp2-orca",
            "pl2-f12-orca",
            "pl2-f12-molpro",
            "fast-molpro",
            "pl2-lite-f12-molpro",
            "pl2-lite-mp2-molpro",
            "pl2-lite-db-molpro",
            "l2-lite-db-molpro",
            "l2-lite-f12-molpro",
            "l2f12-lite-hybrid-molpro",
            "pl2f12-lite-hybrid-molpro",
            "pl2f12-may-lite-molpro",
            "pfpa-lite-molpro",
            "l2fpa-lite-molpro",
            "l2fpa-molpro",
            "cheap-lite-molpro",
            "sherrill-tq-dz-cv-molpro",
            "orca",
            "nwchem",
            "molpro",
            "mrcc",
            "pcs2-orca",
            "ppcs2-orca",
            "pcs2-molpro",
            "l2f12-may-molpro",
            "l2f12-may-lite-molpro",
            "ppcs2-molpro",
            "pcs2-mrcc",
            "ppcs2-mrcc",
            "cfour",
            "xtb",
            "matrix-gfn2",
            "gfnff",
            "pyscf",
            "pyfock",
            "et",
            "zaff",
        ),
        help="Use a built-in MATRIX QM or resident ZAFF adapter instead of --engine-command",
    )
    link_optimize_run.add_argument("--route", default="")
    link_optimize_run.add_argument("--method", default="")
    link_optimize_run.add_argument("--basis", default="")
    link_optimize_run.add_argument(
        "--basis-file",
        type=Path,
        help="Gaussian94 basis appended to Gaussian-compatible point inputs",
    )
    link_optimize_run.add_argument("--charge", type=int, default=0)
    link_optimize_run.add_argument("--multiplicity", type=int, default=1)
    link_optimize_run.add_argument("--electronic-state", type=int, default=0)
    link_optimize_run.add_argument("--excited-states", type=int)
    link_optimize_run.add_argument(
        "--state-spin", choices=("singlet", "triplet"), default="singlet"
    )
    link_optimize_run.add_argument(
        "--state-tracking",
        choices=("apoc", "fixed-root"),
        default="apoc",
        help="Follow electronic character with APOC or retain the requested adiabatic root",
    )
    link_optimize_run.add_argument("--freeze-core", action="store_true")
    link_optimize_run.add_argument(
        "--qm-region-atom", action="append", type=int, default=[],
        help="One-based atom index in the QM1/high layer; repeat for the full region",
    )
    link_optimize_run.add_argument(
        "--qm2-region-atom", action="append", type=int, default=[],
        help="One-based atom index in an optional second QM region",
    )
    link_optimize_run.add_argument("--mm-region-atom", action="append", type=int, default=[])
    link_optimize_run.add_argument("--oniom-atom-type", action="append", default=[])
    link_optimize_run.add_argument(
        "--oniom-low-backend",
        choices=("matrix-gfn2", "gfnff"),
        default="",
        help="Resident low-level backend for the internal subtractive ONIOM route",
    )
    link_optimize_run.add_argument(
        "--topology-bond", action="append", default=[], metavar="I-J",
        help="Covalent boundary bond (one-based indices) used to place Gaussian H link atoms",
    )
    link_optimize_run.add_argument(
        "--electrostatic-embedding", action="store_true",
        help="Use electrostatic embedding for the layered QM/MM route",
    )
    link_optimize_run.add_argument("--link-atom-scale", type=float, default=0.723)
    link_optimize_run.add_argument(
        "--reuse-density-projection",
        action="store_true",
        help=(
            "Project and extrapolate the backend's density and effective-Hamiltonian "
            "matrices jointly between accepted LINK points"
        ),
    )
    link_optimize_run.add_argument(
        "--initial-scf-density-artifact",
        type=Path,
        help="Converged lower-rung Gaussian checkpoint used as the first-point density guess",
    )
    link_optimize_run.add_argument(
        "--gaussian-native-checkpoint-restart",
        action="store_true",
        help="Use Gaussian Guess=Read from the initial and accepted-point checkpoints",
    )
    link_optimize_run.add_argument(
        "--adaptive-electronic-accuracy",
        action="store_true",
        help=(
            "Use the frozen three-tier analytic Gaussian protocol: SG1/SCF=10^-6, "
            "Fine/SCF=10^-7, then UltraFine/SCF=10^-8 near convergence"
        ),
    )
    link_optimize_run.add_argument(
        "--gaussian-first-point-relaxed-accuracy",
        action="store_true",
        help=(
            "Use SCF=10^-6/FineGrid only for the first Gaussian point, then "
            "SCF=10^-8/UltraFineGrid for every subsequent point"
        ),
    )
    link_optimize_run.add_argument(
        "--pyfock-initial-guess",
        choices=("core", "pbe", "hf_sto3g", "lda_sto3g", "r2scan_sto3g"),
        default="core",
    )
    link_optimize_run.add_argument("--executable")
    link_optimize_run.add_argument("--backend-launcher-json", default="")
    link_optimize_run.add_argument(
        "--force-field", type=Path, help="Compiled ARCHITECT model for GFN-FF or ZAFF"
    )
    link_optimize_run.add_argument(
        "--zaff-library", type=Path, help="ZAFF library directory or manifest"
    )
    link_optimize_run.add_argument(
        "--extra-arg",
        action="append",
        default=[],
        help="Additional backend keyword/argument; repeat as needed",
    )
    link_optimize_run.add_argument(
        "--gradient-mode",
        choices=("analytic", "hybrid", "numerical", "cartesian-numerical"),
        default="analytic",
        help=(
            "analytic: backend gradient; numerical: adaptive parallel LINK/SONIC energy "
            "differences; cartesian-numerical: diagnostic backend 3N energy differences"
        ),
    )
    link_initialization_run = link_sub.add_parser(
        "initialization-run",
        help="Run the frozen general geometry/Hessian initialization protocol",
    )
    link_initialization_run.add_argument("xyzin", type=Path)
    link_initialization_run.add_argument("--run-dir", type=Path, required=True)
    link_initialization_run.add_argument("--request", type=Path, required=True)
    link_initialization_run.add_argument("--optimized-xyzin", type=Path)
    link_optimize_run.add_argument("--numerical-gradient-step-bohr", type=float, default=1.0e-3)
    link_optimize_run.add_argument(
        "--numerical-gradient-stencil", choices=("central", "forward"), default="forward"
    )
    link_optimize_run.add_argument("--backend-workers", type=int, default=1)
    link_optimize_run.add_argument(
        "--coordinate-workers",
        type=int,
        default=1,
        help=(
            "Independent C++ coordinate-kernel workers (1-8); this does not "
            "increase calculator/BLAS threads"
        ),
    )
    link_optimize_run.add_argument("--composite-parallel-workers", type=int, default=1)
    link_optimize_run.add_argument("--backend-memory-gb", type=int)
    link_optimize_run.add_argument(
        "--coordinate-kind",
        choices=(
            "cartesian",
            "sycart",
            "sonic",
            "typed_onic",
            "simple-redundant",
            "simple-delocalized",
            "hessian-modes",
        ),
        default="cartesian",
    )
    link_optimize_run.add_argument(
        "--symmetry-group",
        default=None,
        help=(
            "Point-group subgroup to retain in SMITH/LINK (for example C3 from a C3v input); "
            "the full ORACLE operation set remains frozen in the input artifact"
        ),
    )
    link_optimize_run.add_argument(
        "--endpoint-connectivity-candidate",
        type=Path,
        help=(
            "Alternative endpoint-informed TS xyzin; requires a supplied Cartesian "
            "initial Hessian and is selected by the SMITH mode/curvature gate"
        ),
    )
    link_optimize_run.add_argument(
        "--reactive-sonic-pool",
        type=Path,
        help=(
            "Frozen redundant multi-topology TS pool; LINK constructs an exact-rank "
            "Hessian-adapted reactive chart from the supplied Cartesian initial Hessian"
        ),
    )
    link_optimize_run.add_argument(
        "--coordinate",
        action="append",
        default=[],
        help="SONIC coordinate label/name/index; repeat for a reduced active space",
    )
    link_optimize_run.add_argument(
        "--variables",
        type=Path,
        help="JSON active-variable contract; non-SONIC variables are projected onto SONIC",
    )
    link_optimize_run.add_argument("--max-steps", type=int, default=50)
    link_optimize_run.add_argument(
        "--automatic-sycarts",
        action="store_true",
        help=(
            "Select the earliest certified SYCART-to-SONIC handoff from the "
            "Cartesian gradient and the freshly perceived SONIC condition number"
        ),
    )
    link_optimize_run.add_argument(
        "--sycart-probe-interval", type=int, choices=(5, 9, 10), default=10
    )
    link_optimize_run.add_argument("--sycart-max-steps", type=int, default=36)
    link_optimize_run.add_argument(
        "--stationary-point",
        choices=("minimum", "transition-state", "automatic"),
        default="minimum",
        help="Optimize a minimum or follow one Hessian mode to a first-order saddle",
    )
    link_optimize_run.add_argument(
        "--transition-mode",
        type=int,
        default=1,
        help="One-based Hessian eigenmode followed uphill for --stationary-point transition-state",
    )
    link_optimize_run.add_argument("--transition-mode-overlap-threshold", type=float, default=0.5)
    link_optimize_run.add_argument(
        "--allow-approximate-final-hessian",
        action="store_true",
        help="Do not make an exact final Cartesian Hessian mandatory for TS convergence",
    )
    link_optimize_run.add_argument(
        "--compute-final-hessian",
        action="store_true",
        help="Calculate and classify the final Cartesian Hessian",
    )
    link_optimize_run.add_argument(
        "--minimum-recovery",
        action="store_true",
        help=(
            "After an exact final Hessian classifies a minimum search as index > 0, "
            "optimize independent +/- branches along its most negative mode"
        ),
    )
    link_optimize_run.add_argument(
        "--minimum-recovery-displacement",
        type=float,
        default=0.05,
        metavar="ANGSTROM",
        help="Maximum per-atom displacement for each signed recovery seed (default: 0.05)",
    )
    link_optimize_run.add_argument(
        "--minimum-recovery-frequency-cutoff",
        type=float,
        default=-1.0e-6,
        metavar="CM-1",
        help="Negative-frequency cutoff used to select recovery modes (default: -1e-6)",
    )
    link_optimize_run.add_argument(
        "--minimum-recovery-mode-degeneracy-tolerance",
        type=float,
        default=10.0,
        metavar="CM-1",
        help=(
            "Frequency tolerance for treating the lowest unstable modes as one "
            "degenerate order-parameter subspace (default: 10)"
        ),
    )
    link_optimize_run.add_argument(
        "--transition-state-branching",
        action="store_true",
        help=(
            "For an exact index-two TS, branch along the unique transverse "
            "symmetry-breaking imaginary mode and recertify an index-one TS"
        ),
    )
    link_optimize_run.add_argument(
        "--ts-branch-displacement",
        type=float,
        default=0.05,
        metavar="ANGSTROM",
        help="Maximum per-atom displacement for signed TS branches (default: 0.05)",
    )
    link_optimize_run.add_argument(
        "--ts-mode-degeneracy-tolerance",
        type=float,
        default=10.0,
        metavar="CM-1",
        help=(
            "Resolve the two imaginary modes by a symmetry projector when their "
            "frequency separation is at most this value (default: 10.0)"
        ),
    )
    irc_options = link_optimize_run.add_mutually_exclusive_group()
    irc_options.add_argument(
        "--verify-irc", action="store_true", help="Verify both IRC branches after optimization"
    )
    irc_options.add_argument("--skip-irc", action="store_true", help="Skip IRC verification (default)")
    link_optimize_run.add_argument("--irc-step-size", type=float, default=0.05)
    link_optimize_run.add_argument("--irc-max-steps", type=int, default=64)
    link_optimize_run.add_argument("--irc-gradient-tolerance", type=float, default=1.0e-4)
    link_optimize_run.add_argument(
        "--irc-target-geometry",
        type=Path,
        action="append",
        default=[],
        help="Declared minimum XYZ; repeat exactly twice for endpoint assignment",
    )
    link_optimize_run.add_argument("--irc-target-rmsd-tolerance", type=float, default=0.075)
    link_optimize_run.add_argument(
        "--irc-continuation-report",
        type=Path,
        help="Prior LINK irc_verification.json containing full-state checkpoints",
    )
    link_optimize_run.add_argument(
        "--convergence",
        choices=("normal", "tight", "geometry-seed"),
        default="normal",
        help=(
            "LINK convergence profile; geometry-seed is the frozen xTB-normal "
            "role profile for lower-level starting geometries"
        ),
    )
    link_optimize_run.add_argument("--trust-radius", type=float, default=0.3)
    link_optimize_run.add_argument("--max-trust-radius", type=float, default=0.3)
    link_optimize_run.add_argument("--gradient-tolerance", type=float, default=4.5e-4)
    link_optimize_run.add_argument("--step-tolerance", type=float, default=1.8e-3)
    link_optimize_run.add_argument("--energy-tolerance", type=float, default=1.0e-6)
    link_optimize_run.add_argument("--max-force-tolerance", type=float)
    link_optimize_run.add_argument("--rms-force-tolerance", type=float)
    link_optimize_run.add_argument("--max-displacement-tolerance", type=float)
    link_optimize_run.add_argument("--rms-displacement-tolerance", type=float)
    link_optimize_run.add_argument("--fd-step", type=float, default=0.005)
    link_optimize_run.add_argument(
        "--fd-calibrated-step", action="append", nargs=2, default=[], metavar=("LABEL", "BOHR"),
        help="Set the centered gradient step for a quadraticized direction along its normalized tangent",
    )
    link_optimize_run.add_argument(
        "--fd-calibrated-signed-step", action="append", nargs=2, default=[], metavar=("LABEL", "BOHR"),
        help="Set a centered gradient step on the signed ESALC-I coordinate, as in the parabolic model",
    )
    link_optimize_run.add_argument(
        "--fd-forward-error-budget", type=float, metavar="HARTREE",
        help="Calibrate the forward gradient step using the energy-difference error budget",
    )
    link_optimize_run.add_argument("--fd-hard-characteristic-scale", type=float, default=0.05)
    link_optimize_run.add_argument("--fd-soft-characteristic-scale", type=float, default=0.20)
    link_optimize_run.add_argument("--fd-min-step", type=float, default=2.0e-3)
    link_optimize_run.add_argument("--fd-max-step", type=float, default=0.05)
    link_optimize_run.add_argument("--energy-noise", type=float, default=1.0e-8)
    link_optimize_run.add_argument(
        "--numerical-energy-noise-floor",
        type=float,
        default=1.0e-7,
        help="Conservative minimum energy-noise floor used when analytic gradients are disabled",
    )
    link_optimize_run.add_argument(
        "--auto-energy-noise-samples",
        type=int,
        default=0,
        help="Repeat the initial point this many times to estimate the energy noise floor for FD steps",
    )
    link_optimize_run.add_argument("--fd-refresh-interval", type=int, default=3)
    link_optimize_run.add_argument("--fd-gradient-change-tolerance", type=float, default=1.0e-4)
    link_optimize_run.add_argument("--selective-min-refresh-fraction", type=float, default=0.25)
    link_optimize_run.add_argument("--selective-coupling-threshold", type=float, default=0.05)
    link_optimize_run.add_argument("--selective-fallback-rejections", type=int, default=1)
    link_optimize_run.add_argument("--selective-fallback-gradient-growth", type=float, default=1.5)
    link_optimize_run.add_argument("--surrogate-max-samples", type=int, default=12)
    link_optimize_run.add_argument("--fd-parallel-workers", type=int, default=1)
    link_optimize_run.add_argument("--hessian-coupling-threshold", type=float, default=1.0e-8)
    link_optimize_run.add_argument("--min-hessian-eigenvalue", type=float, default=1.0e-4)
    link_optimize_run.add_argument(
        "--initial-hessian-pair-tolerance",
        type=float,
        default=None,
        help="Certified raw xTB pair-tail error in Eh/bohr^2; omitted keeps exact all-pair reference",
    )
    link_optimize_run.add_argument("--max-hessian-condition", type=float, default=1.0e8)
    link_optimize_run.add_argument("--fragment-radial-curvature", type=float)
    link_optimize_run.add_argument("--fragment-tangential-curvature", type=float)
    link_optimize_run.add_argument("--fragment-rotation-curvature", type=float)
    link_optimize_run.add_argument(
        "--fragment-rotation-rebase-threshold",
        type=float,
        default=1.0,
        help="rebase fragment-rotation charts above this reference-relative angle (rad)",
    )
    link_optimize_run.add_argument("--coordinate-phase-max-steps", type=int, default=8)
    link_optimize_run.add_argument("--coordinate-phase-gradient-factor", type=float, default=3.0)
    link_optimize_run.add_argument(
        "--backtransform-continuation-step",
        type=float,
        default=0.12,
        help="Maximum ring/inversion/mixed-soft continuation increment in radians",
    )
    link_optimize_run.add_argument("--backtransform-max-substeps", type=int, default=32)
    link_optimize_run.add_argument(
        "--backtransform-method",
        choices=("hybrid", "geodesic"),
        default="hybrid",
        help="Nonlinear realization used to map SONIC steps to Cartesian geometries",
    )
    link_optimize_run.add_argument(
        "--line-search-reductions",
        type=int,
        default=3,
        help="Maximum step halvings after a rejected first optimization trial",
    )
    link_optimize_run.add_argument(
        "--initial-hessian-model",
        choices=(
            "identity",
            "lindh_swart_special",
            "berny",
            "almloef",
            "hf_sto3g_fd",
            "lda_sto3g_fd",
            "gfn2_xtb",
        ),
        default="lindh_swart_special",
        help="Internal initial-Hessian model used when no explicit Hessian is supplied",
    )
    link_optimize_run.add_argument(
        "--hessian-update",
        choices=("auto", "bfgs", "bofill", "bfgs_bofill", "sella_ts_bfgs", "sr1"),
        default="auto",
    )
    link_optimize_run.add_argument(
        "--step-model",
        choices=("dense-rfo", "quadraticized-rfo", "lbfgs", "auto"),
        default="dense-rfo",
        help=(
            "Dense RFO (default), Morse/Gaussian/periodic quadraticized RFO, "
            "bounded L-BFGS, or property-gated automatic selection"
        ),
    )
    link_optimize_run.add_argument(
        "--standard-trust-solver",
        choices=("rfo", "newton"),
        default="rfo",
        help="Choose the minimum step solver in quadraticized coordinates with standard trust",
    )
    link_optimize_run.add_argument(
        "--profile-trust-solver",
        choices=("off", "rfo", "newton"),
        default="off",
        help=(
            "For quadraticized minima, choose RFO or Newton with trust semiaxes "
            "estimated on a separate GFN2-xTB energy and gradient surface"
        ),
    )
    link_optimize_run.add_argument(
        "--profile-trust-backend",
        choices=("matrix-gfn2", "hf-sto-3g"),
        help="Low-level energy and gradient surface for the trust profiles (default: GFN2-xTB)",
    )
    link_optimize_run.add_argument("--lbfgs-history", type=int, default=8)
    link_optimize_run.add_argument("--lbfgs-min-active-coordinates", type=int, default=512)
    link_optimize_run.add_argument("--lbfgs-dense-memory-limit-mb", type=float, default=256.0)
    link_optimize_run.add_argument("--optimizer-checkpoint-interval", type=int, default=10)
    link_optimize_run.add_argument(
        "--fixed-atom",
        action="append",
        type=int,
        default=[],
        help="One-based atom index held fixed; repeat for multiple atoms",
    )
    link_optimize_run.add_argument("--gdiis", action=argparse.BooleanOptionalAction, default=True)
    link_optimize_run.add_argument("--gdiis-start", type=int, default=3)
    link_optimize_run.add_argument("--gdiis-history", type=int, default=6)
    link_optimize_run.add_argument(
        "--excited-state-gap-control",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Reset GDIIS history and cap the trust radius near excited-state "
            "degeneracies; GDIIS resumes after a coherent local history is rebuilt"
        ),
    )
    link_optimize_run.add_argument("--excited-state-small-gap-hartree", type=float, default=0.015)
    link_optimize_run.add_argument("--excited-state-gap-recovery-factor", type=float, default=1.5)
    link_optimize_run.add_argument("--excited-state-small-gap-trust-scale", type=float, default=0.5)
    link_optimize_run.add_argument("--energy-increase-tolerance", type=float)
    link_optimize_run.add_argument("--coordinate-drift-warning", type=float, default=0.25)
    link_optimize_run.add_argument(
        "--core-valence-exponential",
        "--cv-exponential",
        dest="core_valence_exponential",
        action="store_true",
        help=(
            "Add the ORACLE CV_radial exponential energy, analytic gradient and "
            "Hessian to every LINK backend evaluation"
        ),
    )
    link_optimize_run.add_argument(
        "--chart-lifecycle",
        action="store_true",
        help=(
            "Reassess accepted SONIC geometries through ORACLE and rebuild persistent "
            "chart changes through SMITH"
        ),
    )
    link_optimize_run.add_argument(
        "--soop-reference-definition",
        type=Path,
        help="Frozen pre-SOOP definition whose coordinate-family dimensions remain fixed during SOOP refresh",
    )
    link_optimize_run.add_argument(
        "--frozen-chart-manifest",
        type=Path,
        help="Strict reference corpus used to certify an immutable SONIC chart replay",
    )
    link_optimize_run.add_argument(
        "--frozen-chart-case",
        help="Numeric id or exact case name selected from --frozen-chart-manifest",
    )
    link_optimize_run.add_argument(
        "--initial-hessian",
        type=Path,
        help="Optimizer-coordinate Hessian JSON used to seed the quasi-Newton model",
    )
    link_optimize_run.add_argument(
        "--initial-hessian-engine",
        choices=(
            "xyzin",
            "gaussian",
            "g16",
            "gdv",
            "orca",
            "molpro",
            "mrcc",
            "cfour",
            "xtb",
            "pyscf",
            "pyfock",
        ),
        help="Electronic-structure format used by --initial-hessian-file",
    )
    link_optimize_run.add_argument(
        "--initial-hessian-file",
        type=Path,
        help="Cartesian Hessian file/output read through --initial-hessian-engine",
    )
    link_optimize_run.add_argument(
        "--initial-hessian-symmetry-breaking-mode",
        type=int,
        help=(
            "One-based full-precision vibrational mode of an index-two symmetric TS; "
            "verify that the initial geometry was displaced only along this mode while "
            "preserving the exact symmetric-TS Hessian"
        ),
    )
    link_optimize_run.add_argument(
        "--allow-symmetry-lowering",
        action="store_true",
        help=(
            "Explicit consent required by --initial-hessian-symmetry-breaking-mode, "
            "--minimum-recovery and --transition-state-branching; each branch retains "
            "the subgroup that leaves the selected normal mode invariant"
        ),
    )
    link_optimize_run.add_argument(
        "--initial-hessian-kind",
        choices=("qm", "force-field"),
        default="qm",
        help=(
            "Scientific source of an imported/generated Hessian; force-field "
            "always transforms through a pseudo-bond SONIC source basis"
        ),
    )
    link_optimize_run.add_argument(
        "--initial-hessian-gradient-file",
        type=Path,
        help=(
            "Cartesian gradient in hartree/bohr (.json, .npy or text); when supplied, "
            "explicitly opt into ARCHITECT B-prime for a diagnostic exact "
            "off-equilibrium transformation. Initial Hessian guesses omit B-prime "
            "by default."
        ),
    )
    link_optimize_run.add_argument(
        "--initial-hessian-b-prime-workers",
        type=int,
        default=0,
        help=(
            "Workers used by the optional ARCHITECT sparse analytic B-prime "
            "diagnostic (0=automatic)"
        ),
    )
    link_optimize_run.add_argument("--initial-hessian-cfour-grd", type=Path)
    link_optimize_run.add_argument("--initial-hessian-cfour-output", type=Path)
    link_optimize_run.add_argument(
        "--initial-hessian-gaussian",
        type=Path,
        help=(
            "Deprecated compatibility alias for "
            "--initial-hessian-engine gaussian --initial-hessian-file"
        ),
    )
    link_optimize_run.add_argument(
        "--initial-hessian-seed-backend",
        choices=(
            "gaussian",
            "g16",
            "gdv",
            "orca",
            "molpro",
            "mrcc",
            "cfour",
            "xtb",
            "matrix-gfn2",
            "gfnff",
            "pyscf",
        ),
        help="Run a low-level frequency/Hessian job before optimization and use it as seed",
    )
    link_optimize_run.add_argument(
        "--initial-hessian-seed-command",
        default="",
        help=(
            "External Hessian seed command. Placeholders: {xyzin}, {workdir}, "
            "{hessian}, {output}. Use with --initial-hessian-seed-backend and "
            "--initial-hessian-file when a backend-specific input is needed."
        ),
    )
    link_optimize_run.add_argument(
        "--initial-hessian-seed-executable",
        default="",
        help="Executable used only by the initial-Hessian seed backend",
    )
    link_optimize_run.add_argument(
        "--initial-hessian-seed-route",
        default="",
        help="Route/options for built-in low-level Hessian seed jobs",
    )
    link_optimize_run.add_argument(
        "--initial-hessian-seed-method",
        default="",
        help="Method for built-in low-level Hessian seed jobs when route is not used",
    )
    link_optimize_run.add_argument(
        "--initial-hessian-seed-basis",
        default="",
        help="Basis for built-in low-level Hessian seed jobs when route is not used",
    )
    link_optimize_run.add_argument(
        "--initial-hessian-gaussian-route",
        help=(
            "Deprecated compatibility alias for "
            "--initial-hessian-seed-backend gaussian --initial-hessian-seed-route"
        ),
    )
    link_optimize_run.add_argument(
        "--initial-hessian-run-dir",
        type=Path,
        help="Run directory for generated Hessian seed jobs (default: <run-dir>/hessian_seed)",
    )
    link_optimize_run.add_argument("--symmetry-reduction", action="store_true")
    link_optimize_run.add_argument(
        "--require-frozen-symmetry-contract",
        action="store_true",
        help=(
            "Fail closed unless the supplied SONIC model preserves its frozen "
            "ORACLE point group throughout the optimization"
        ),
    )
    link_optimize_run.add_argument("--no-analytic-gradient", action="store_true")
    link_optimize_run.add_argument("--cache-tolerance", type=float, default=1.0e-10)
    link_optimize_run.add_argument(
        "--resume",
        action="store_true",
        help=(
            "Resume from the validated run-directory cache, including completed "
            "terms of an interrupted composite point"
        ),
    )
    link_optimize_run.add_argument("--timeout", type=float)
    link_optimize_gf = link_sub.add_parser(
        "optimize-gf",
        help="Run geometry optimization, write the optimized xyzin, then launch GF/SONIC",
    )
    link_optimize_gf.add_argument("xyzin", type=Path)
    link_optimize_gf.add_argument("--run-dir", type=Path, required=True)
    link_optimize_gf.add_argument("--optimized-xyzin", type=Path)
    link_optimize_gf.add_argument("--engine-command", default="")
    link_optimize_gf.add_argument(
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
            "pyfock",
            "et",
            "zaff",
        ),
        help="Use a built-in MATRIX QM or resident ZAFF adapter instead of --engine-command",
    )
    link_optimize_gf.add_argument("--route", default="")
    link_optimize_gf.add_argument("--method", default="")
    link_optimize_gf.add_argument("--basis", default="")
    link_optimize_gf.add_argument("--charge", type=int, default=0)
    link_optimize_gf.add_argument("--multiplicity", type=int, default=1)
    link_optimize_gf.add_argument("--executable")
    link_optimize_gf.add_argument("--backend-launcher-json", default="")
    link_optimize_gf.add_argument(
        "--force-field", type=Path, help="Compiled ARCHITECT model for GFN-FF or ZAFF"
    )
    link_optimize_gf.add_argument(
        "--zaff-library", type=Path, help="ZAFF library directory or manifest"
    )
    link_optimize_gf.add_argument(
        "--coordinate-kind",
        choices=("cartesian", "sycart", "sonic", "typed_onic"),
        default="sonic",
    )
    link_optimize_gf.add_argument(
        "--symmetry-group",
        default=None,
        help="Point-group subgroup to retain in SMITH/LINK, e.g. C3 from C3v",
    )
    link_optimize_gf.add_argument("--coordinate", action="append", default=[])
    link_optimize_gf.add_argument("--max-steps", type=int, default=50)
    link_optimize_gf.add_argument(
        "--stationary-point",
        choices=("minimum", "transition-state", "automatic"),
        default="minimum",
    )
    link_optimize_gf.add_argument("--transition-mode", type=int, default=1)
    link_optimize_gf.add_argument("--transition-mode-overlap-threshold", type=float, default=0.5)
    link_optimize_gf.add_argument("--allow-approximate-final-hessian", action="store_true")
    link_optimize_gf.add_argument(
        "--compute-final-hessian",
        action="store_true",
        help="Calculate and classify the final Cartesian Hessian",
    )
    irc_options = link_optimize_gf.add_mutually_exclusive_group()
    irc_options.add_argument(
        "--verify-irc", action="store_true", help="Verify both IRC branches after optimization"
    )
    irc_options.add_argument("--skip-irc", action="store_true", help="Skip IRC verification (default)")
    link_optimize_gf.add_argument("--irc-step-size", type=float, default=0.05)
    link_optimize_gf.add_argument("--irc-max-steps", type=int, default=64)
    link_optimize_gf.add_argument("--irc-gradient-tolerance", type=float, default=1.0e-4)
    link_optimize_gf.add_argument(
        "--irc-target-geometry",
        type=Path,
        action="append",
        default=[],
        help="Declared minimum XYZ; repeat exactly twice for endpoint assignment",
    )
    link_optimize_gf.add_argument("--irc-target-rmsd-tolerance", type=float, default=0.075)
    link_optimize_gf.add_argument(
        "--irc-continuation-report",
        type=Path,
        help="Prior LINK irc_verification.json containing full-state checkpoints",
    )
    link_optimize_gf.add_argument("--trust-radius", type=float, default=0.2)
    link_optimize_gf.add_argument("--max-trust-radius", type=float, default=0.5)
    link_optimize_gf.add_argument("--gradient-tolerance", type=float, default=4.5e-4)
    link_optimize_gf.add_argument("--step-tolerance", type=float, default=1.8e-3)
    link_optimize_gf.add_argument("--energy-tolerance", type=float, default=1.0e-6)
    link_optimize_gf.add_argument("--fd-step", type=float, default=0.005)
    link_optimize_gf.add_argument("--fd-min-step", type=float, default=2.0e-3)
    link_optimize_gf.add_argument("--fd-max-step", type=float, default=0.05)
    link_optimize_gf.add_argument("--energy-noise", type=float, default=1.0e-8)
    link_optimize_gf.add_argument("--fd-refresh-interval", type=int, default=3)
    link_optimize_gf.add_argument("--fd-gradient-change-tolerance", type=float, default=1.0e-4)
    link_optimize_gf.add_argument("--selective-min-refresh-fraction", type=float, default=0.25)
    link_optimize_gf.add_argument("--selective-coupling-threshold", type=float, default=0.05)
    link_optimize_gf.add_argument("--selective-fallback-rejections", type=int, default=1)
    link_optimize_gf.add_argument("--selective-fallback-gradient-growth", type=float, default=1.5)
    link_optimize_gf.add_argument("--surrogate-max-samples", type=int, default=12)
    link_optimize_gf.add_argument("--fd-parallel-workers", type=int, default=1)
    link_optimize_gf.add_argument("--hessian-coupling-threshold", type=float, default=1.0e-8)
    link_optimize_gf.add_argument("--min-hessian-eigenvalue", type=float, default=1.0e-4)
    link_optimize_gf.add_argument("--max-hessian-condition", type=float, default=1.0e8)
    link_optimize_gf.add_argument("--fragment-radial-curvature", type=float)
    link_optimize_gf.add_argument("--fragment-tangential-curvature", type=float)
    link_optimize_gf.add_argument("--fragment-rotation-curvature", type=float)
    link_optimize_gf.add_argument(
        "--fragment-rotation-rebase-threshold",
        type=float,
        default=1.0,
        help="rebase fragment-rotation charts above this reference-relative angle (rad)",
    )
    link_optimize_gf.add_argument("--coordinate-phase-max-steps", type=int, default=8)
    link_optimize_gf.add_argument("--coordinate-phase-gradient-factor", type=float, default=3.0)
    link_optimize_gf.add_argument(
        "--backtransform-continuation-step",
        type=float,
        default=0.12,
        help="Maximum ring/inversion/mixed-soft continuation increment in radians",
    )
    link_optimize_gf.add_argument("--backtransform-max-substeps", type=int, default=32)
    link_optimize_gf.add_argument(
        "--backtransform-method",
        choices=("hybrid", "geodesic"),
        default="hybrid",
        help="Nonlinear realization used to map SONIC steps to Cartesian geometries",
    )
    link_optimize_gf.add_argument(
        "--line-search-reductions",
        type=int,
        default=3,
        help="Maximum step halvings after a rejected first optimization trial",
    )
    link_optimize_gf.add_argument(
        "--initial-hessian-model",
        choices=(
            "lindh_swart_special",
            "berny",
            "almloef",
            "hf_sto3g_fd",
            "lda_sto3g_fd",
            "gfn2_xtb",
        ),
        default="lindh_swart_special",
        help="Internal initial-Hessian model used when no explicit Hessian is supplied",
    )
    link_optimize_gf.add_argument(
        "--hessian-update",
        choices=("auto", "bfgs", "bofill", "bfgs_bofill", "sella_ts_bfgs", "sr1"),
        default="auto",
    )
    link_optimize_gf.add_argument("--gdiis", action=argparse.BooleanOptionalAction, default=True)
    link_optimize_gf.add_argument("--gdiis-start", type=int, default=2)
    link_optimize_gf.add_argument("--gdiis-history", type=int, default=6)
    link_optimize_gf.add_argument("--energy-increase-tolerance", type=float)
    link_optimize_gf.add_argument("--coordinate-drift-warning", type=float, default=0.25)
    link_optimize_gf.add_argument("--no-analytic-gradient", action="store_true")
    link_optimize_gf.add_argument("--cache-tolerance", type=float, default=1.0e-10)
    link_optimize_gf.add_argument("--initial-hessian", type=Path)
    link_optimize_gf.add_argument(
        "--initial-hessian-engine",
        choices=(
            "xyzin",
            "gaussian",
            "g16",
            "gdv",
            "orca",
            "molpro",
            "mrcc",
            "cfour",
            "xtb",
            "pyscf",
            "pyfock",
        ),
    )
    link_optimize_gf.add_argument("--initial-hessian-file", type=Path)
    link_optimize_gf.add_argument(
        "--initial-hessian-kind",
        choices=("qm", "force-field"),
        default="qm",
    )
    link_optimize_gf.add_argument(
        "--initial-hessian-b-prime-workers",
        type=int,
        default=0,
        help=(
            "Workers used by the optional ARCHITECT sparse analytic B-prime "
            "diagnostic (0=automatic)"
        ),
    )
    link_optimize_gf.add_argument("--initial-hessian-cfour-grd", type=Path)
    link_optimize_gf.add_argument("--initial-hessian-cfour-output", type=Path)
    link_optimize_gf.add_argument(
        "--initial-hessian-seed-backend",
        choices=(
            "gaussian",
            "g16",
            "gdv",
            "orca",
            "molpro",
            "mrcc",
            "cfour",
            "xtb",
            "pyscf",
        ),
    )
    link_optimize_gf.add_argument("--initial-hessian-seed-command", default="")
    link_optimize_gf.add_argument("--initial-hessian-seed-executable", default="")
    link_optimize_gf.add_argument("--initial-hessian-seed-route", default="")
    link_optimize_gf.add_argument("--initial-hessian-seed-method", default="")
    link_optimize_gf.add_argument("--initial-hessian-seed-basis", default="")
    link_optimize_gf.add_argument("--initial-hessian-run-dir", type=Path)
    link_optimize_gf.add_argument("--gf-fchk", type=Path)
    link_optimize_gf.add_argument(
        "--gf-hessian-engine",
        choices=(
            "xyzin",
            "gaussian",
            "g16",
            "gdv",
            "orca",
            "molpro",
            "mrcc",
            "cfour",
            "xtb",
            "pyscf",
            "pyfock",
        ),
    )
    link_optimize_gf.add_argument("--gf-hessian-file", type=Path)
    link_optimize_gf.add_argument("--gf-hessian-cfour-grd", type=Path)
    link_optimize_gf.add_argument("--gf-hessian-cfour-output", type=Path)
    link_optimize_gf.add_argument("--gf-out", type=Path)
    link_optimize_gf.add_argument("--gf-csv-dir", type=Path)
    link_optimize_gf.add_argument("--gf-symmetry-blocks", action="store_true")
    link_optimize_gf.add_argument("--gf-write-hessian-section", action="store_true")
    link_optimize_gf.add_argument("--no-gf-section", action="store_true")
    link_optimize_gf.add_argument("--timeout", type=float)
    link_benchmark_optimizer = link_sub.add_parser(
        "benchmark-optimizer",
        help="Run compact LINK optimizer validation benchmarks",
    )
    link_benchmark_optimizer.add_argument("--run-dir", type=Path, required=True)
    link_benchmark_optimizer.add_argument("--max-steps", type=int, default=20)
    link_benchmark_optimizer.add_argument("--include-sonic", action="store_true")
    link_optimize_chain = link_sub.add_parser(
        "optimize-chain",
        help="Run a persistent multilevel MATRIX optimization chain from SMILES or XYZ",
    )
    chain_source = link_optimize_chain.add_mutually_exclusive_group(required=True)
    chain_source.add_argument("--smiles")
    chain_source.add_argument("--xyz", type=Path)
    link_optimize_chain.add_argument("--run-dir", type=Path, required=True)
    link_optimize_chain.add_argument(
        "--background",
        action="store_true",
        help="Detach the complete multilevel chain and return its PID",
    )
    link_optimize_chain.add_argument("--title", default="")
    link_optimize_chain.add_argument("--charge", type=int)
    link_optimize_chain.add_argument("--multiplicity", type=int)
    link_optimize_chain.add_argument("--random-seed", type=int, default=61453)
    link_optimize_chain.add_argument(
        "--level",
        action="append",
        default=[],
        help=(
            "JSON object defining one level, e.g. "
            '\'{"name":"hf-sto3g","backend":"gaussian","route":"#p HF/STO-3G Force"}\''
        ),
    )
    link_optimize_chain.add_argument(
        "--level-file",
        type=Path,
        help="JSON file containing either a list of level objects or {'levels': [...]}",
    )
    link_report = link_sub.add_parser(
        "report",
        help="Write human-readable and JSON reports from a multilevel optimization manifest",
    )
    link_report.add_argument("manifest", type=Path)
    link_report.add_argument("--out", type=Path, default=Path("optimization_report.txt"))
    link_report.add_argument("--json-out", type=Path, default=Path("optimization_report.json"))
    link_report.add_argument("--title", default="")
    link_report.add_argument("--charge", type=int)
    link_report.add_argument("--multiplicity", type=int)
    link_report.add_argument("--initial-geometry-source", default="")
