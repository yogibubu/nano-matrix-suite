"""Terminal fallback for Keymaker conversational project guide."""

from __future__ import annotations

import argparse
from dataclasses import asdict, replace
from datetime import datetime, timezone
import json
import os
import platform
from pathlib import Path
import shlex
import subprocess
import sys
import sysconfig
import tarfile


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Start a guided MATRIX project with Keymaker")
    parser.add_argument("--relaxed-scan-continuation", type=Path,
                        help="Prepare a general LINK scan restart with geometry, electronic state and BFGS reuse")
    parser.add_argument("--scan-continuation-output", type=Path)
    parser.add_argument("--adiabatic-shift-analysis", type=Path)
    parser.add_argument("--adiabatic-shift-analysis-output", type=Path)
    parser.add_argument("--ground-vpt2-control", type=Path)
    parser.add_argument("--ground-vpt2-control-output", type=Path)
    parser.add_argument("--planar-reference-audit", type=Path)
    parser.add_argument("--planar-reference-audit-output", type=Path)
    parser.add_argument("--spectral-preanalysis", type=Path, help="Run frozen SATI or TRINITY spectral diagnostics")
    parser.add_argument("--spectral-preanalysis-output", type=Path)
    parser.add_argument("--coupled-thermal-vibronic", type=Path,
                        help="Run the registered TRINITY NAC/LVC/thermofield workflow")
    parser.add_argument("--coupled-thermal-output", type=Path)
    parser.add_argument("--coupled-thermal-checkpoints", type=Path,
        help="Preserve and resume v4/v5/v6/v7/v8 thermal preparation, propagation and completed basis budgets")
    parser.add_argument("--relaxed-dvr-path", type=Path,
                        help="Run the registered SMITH/LINK finite DVR acquisition")
    parser.add_argument("--dvr-path-output", type=Path)
    parser.add_argument("--dvr-path-prepare-only", action="store_true")
    parser.add_argument("--dvr-path-report-only", action="store_true",
                        help="Report completed state-tracked points without electronic calculations")
    parser.add_argument("--analytic-dvr-fit", type=Path,
                        help="Qualify a sparse analytic DVR fit through its registered owner")
    parser.add_argument("--mc-embedding", type=Path,
                        help="Run the registered native multireference embedding queue")
    parser.add_argument("--mc-embedding-output", type=Path)
    parser.add_argument("--mc-reference", type=Path,
                        help="Run the registered native active-space selection or extension")
    parser.add_argument("--mc-reference-output", type=Path)
    parser.add_argument("--solution-spectroscopy", type=Path,
                        help="Execute a registered perception/solvent/anharmonic-PMM handoff request")
    parser.add_argument("--solution-output", type=Path)
    parser.add_argument("--solution-directory", type=Path)
    parser.add_argument("--projects-dir", type=Path, default=Path.cwd())
    parser.add_argument("--photophysical-rate-request", type=Path,
                        help="Prepare a certified QM-backend plan for a photophysical rate")
    parser.add_argument("--photophysical-rate-plan", type=Path,
                        help="Write the rate plan or missing-capability report as JSON")
    parser.add_argument(
        "--project-root",
        type=Path,
        help="Existing Keymaker project using the structure_to_sonic recipe",
    )
    parser.add_argument("--hybrid-fchk", type=Path, help="Stationary harmonic FCHK")
    parser.add_argument(
        "--hybrid-path-pair",
        type=Path,
        nargs=2,
        action="append",
        default=[],
        metavar=("LOWER", "UPPER"),
        help="Flanking path geometries; repeat for a multidimensional path block",
    )
    parser.add_argument("--hybrid-anharmonic-log", type=Path)
    parser.add_argument("--hybrid-dvr-levels", type=Path)
    parser.add_argument("--hybrid-checkpoint", default="")
    parser.add_argument(
        "--ring-target-cp",
        help="Comma-separated complete N-3 Cartesian Cremer-Pople target vector in angstrom",
    )
    parser.add_argument("--ring-index", type=int, default=1, help="One-based ORACLE ring index")
    parser.add_argument(
        "--ring-angle-weights",
        default="",
        help="Optional comma-separated positive weight for each ring valence angle",
    )
    parser.add_argument(
        "--ring-output-dir",
        type=Path,
        help="Output directory for the complete reconstructed molecule and audit manifest",
    )
    parser.add_argument("--hybrid-route", default="")
    parser.add_argument("--hybrid-processors", type=int)
    parser.add_argument("--hybrid-memory", default="")
    parser.add_argument("--hybrid-minimum-principal-overlap", type=float, default=0.90)
    parser.add_argument("--hybrid-minimum-projection-gap", type=float, default=0.10)
    parser.add_argument("--hybrid-maximum-active-projection", type=float, default=0.20)
    parser.add_argument("--hybrid-minimum-tangent-singular-value", type=float, default=1.0e-6)
    parser.add_argument("--hybrid-maximum-mode-orthogonality-error", type=float, default=1.0e-5)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--structure", type=Path, help="Structure file for ORACLE perception")
    source.add_argument("--smiles", help="SMILES string for ORACLE perception")
    source.add_argument(
        "--msr", type=Path, help="Legacy MSR file for automatic MORPHEUS refinement"
    )
    parser.add_argument(
        "--msr-fit-regularization-scale",
        type=float,
        default=0.0,
        help=(
            "Explicit MORPHEUS sensitivity regularization for selected soft SONIC "
            "coordinates; zero preserves the unregularized default"
        ),
    )
    parser.add_argument(
        "--msr-exclude-rotational-constant",
        action="append",
        default=[],
        metavar="LABEL:COMPONENT",
        help=(
            "Explicitly omit one incompatible A, B or C constant from both the free "
            "and constrained MORPHEUS fits; repeatable and recorded in the contract"
        ),
    )
    parser.add_argument(
        "--backend",
        choices=(
            "auto",
            "gdv",
            "l2-mp2-g16",
            "junchs-gdv",
            "junchs-cfour",
            "junchs-molpro",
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
            "l2f12-may-lite-molpro",
            "cheap-lite-molpro",
            "fpa-q5-t-cv-molpro",
            "fpa-haq5-hat-cv-molpro",
            "sherrill-tq-dz-cv-molpro",
            "gaussian",
            "g16",
            "orca",
            "nwchem",
            "std2",
            "turbomole",
            "molpro",
            "mrcc",
            "cfour",
            "xtb",
            "matrix-gfn2",
            "pyscf",
            "pyfock",
            "et",
            "zaff",
            "external",
            "pcs2-orca",
            "ppcs2-orca",
            "pcs2-molpro",
            "l2f12-may-molpro",
            "ppcs2-molpro",
            "pcs2-mrcc",
            "ppcs2-mrcc",
        ),
        default="auto",
        help="LINK E/G/H backend for a geometry_optimization project",
    )
    parser.add_argument(
        "--canonical-qm-request",
        type=Path,
        help=(
            "Versioned canonical QM request; uses the same fail-closed MATRIX-QM "
            "resolver and LINK entry point as the CLI"
        ),
    )
    parser.add_argument("--method", default="B3LYP")
    parser.add_argument("--std2-spectrum", action="store_true", help="LINK external std2 vertical spectrum")
    parser.add_argument("--std2-optimize", action="store_true", help="LINK optimization of an APOC-followed std2 state")
    parser.add_argument("--std2-hessian", action="store_true", help="std2 Hessian from central differences of full gradients")
    parser.add_argument("--std2-reference-config", type=Path, help="JSON ground-state provider: pyscf or command")
    parser.add_argument("--std2-gradient-step-bohr", type=float, default=0.01)
    parser.add_argument("--std2-hessian-step-bohr", type=float, default=0.01)
    parser.add_argument("--std2-molden", type=Path)
    parser.add_argument("--std2-workdir", type=Path)
    parser.add_argument("--std2-style", type=int, choices=(0, 1, 2, 3))
    parser.add_argument("--std2-method", choices=("stda", "stddft", "xstda", "xstddft"), default="stda")
    parser.add_argument("--std2-exchange", type=float)
    parser.add_argument("--std2-rsh-preset", choices=("CAMB3LYP", "wB97XD2", "wB97XD3", "wB97MV"))
    parser.add_argument("--std2-window-ev", type=float, default=7.0)
    parser.add_argument("--std2-selection-exponent", type=float, default=4.0)
    parser.add_argument("--std2-threads", type=int, default=1)
    parser.add_argument("--basis", default="def2-SVP")
    parser.add_argument(
        "--basis-file",
        type=Path,
        help="Local Molpro orbital-basis definition (bypasses Basis Set Exchange).",
    )
    parser.add_argument("--route", default="")
    parser.add_argument("--extra-arg", action="append", default=[])
    parser.add_argument(
        "--gradient-mode",
        choices=("analytic", "numerical", "cartesian-numerical", "hybrid"),
        default="analytic",
    )
    parser.add_argument("--numerical-gradient-step-bohr", type=float, default=1.0e-3)
    parser.add_argument(
        "--numerical-gradient-stencil", choices=("central", "forward"), default="forward"
    )
    parser.add_argument("--backend-workers", type=int, default=1)
    parser.add_argument(
        "--fd-parallel-workers",
        type=int,
        default=0,
        help=(
            "Maximum concurrent energy points used by LINK numerical differentiation; "
            "0 selects the largest safe value from assigned CPU, memory and job limits"
        ),
    )
    parser.add_argument("--backend-memory-gb", type=int)
    parser.add_argument("--executable", default="")
    parser.add_argument("--engine-command", default="")
    parser.add_argument("--force-field", type=Path)
    parser.add_argument("--zaff-library", type=Path)
    parser.add_argument("--execution", choices=("local", "remote"), default="local")
    parser.add_argument("--remote-host", default=os.environ.get("MATRIX_REMOTE_HOST", ""))
    parser.add_argument("--remote-root", default=os.environ.get("MATRIX_REMOTE_ROOT", "~/MATRIX"))
    parser.add_argument("--remote-poll-seconds", type=float, default=60.0)
    parser.add_argument("--charge", type=int, default=0)
    parser.add_argument("--multiplicity", type=int, default=1)
    parser.add_argument("--electronic-state", type=int, default=0)
    parser.add_argument("--excited-states", type=int)
    parser.add_argument("--state-spin", choices=("singlet", "triplet"), default="singlet")
    parser.add_argument("--freeze-core", action="store_true")
    parser.add_argument(
        "--qm-region-atom", action="append", type=int, default=[],
        help="One-based atom in the optimized QM1 region; repeat for the complete region",
    )
    parser.add_argument(
        "--qm2-region-atom", action="append", type=int, default=[],
        help="One-based atom in an optional second QM region",
    )
    parser.add_argument("--mm-region-atom", action="append", type=int, default=[])
    parser.add_argument("--oniom-atom-type", action="append", default=[])
    parser.add_argument(
        "--oniom-low-backend",
        choices=("matrix-gfn2", "gfnff"),
        default="",
        help="Resident low-level backend for the internal subtractive ONIOM route",
    )
    parser.add_argument(
        "--topology-bond", action="append", default=[], metavar="I-J",
        help="Covalent boundary bond (one-based atom indices) for Gaussian link atoms",
    )
    parser.add_argument("--electrostatic-embedding", action="store_true")
    parser.add_argument("--link-atom-scale", type=float, default=0.723)
    parser.add_argument(
        "--stationary-point",
        choices=("minimum", "transition-state"),
        default="minimum",
        help="Freeze the MINIMUM or transition-state ORACLE/SMITH/LINK protocol",
    )
    parser.add_argument(
        "--ts-minima",
        type=Path,
        nargs=2,
        metavar=("MINIMUM_A", "MINIMUM_B"),
        help="Prepare a transition-state guess from two minimum geometries",
    )
    parser.add_argument("--ts-guess-output", type=Path)
    parser.add_argument("--ts-guess-images", type=int, default=7)
    parser.add_argument(
        "--ts-atom-mapping",
        default="",
        help="Comma-separated one-based end-point atom indices in first-minimum order",
    )
    parser.add_argument(
        "--coordinate-kind",
        choices=("sonic", "hybrid", "typed_onic", "sycart", "cartesian"),
        default="sonic",
    )
    parser.add_argument("--coordinate", action="append", default=[])
    parser.add_argument("--variables", type=Path)
    parser.add_argument("--max-steps", type=int, default=50)
    parser.add_argument(
        "--step-model",
        choices=("dense-rfo", "quadraticized-rfo", "lbfgs", "auto"),
        default="dense-rfo",
    )
    # A short, fixed history is the robust default for projected Cartesian
    # (SYCART) steps: it preserves the compiled linear-memory path without
    # allowing stale curvature pairs to dominate medium-size basins.  Users
    # can still request a different history explicitly for qualified studies.
    parser.add_argument("--lbfgs-history", type=int, default=8)
    parser.add_argument("--lbfgs-min-active-coordinates", type=int, default=512)
    parser.add_argument("--lbfgs-dense-memory-limit-mb", type=float, default=256.0)
    parser.add_argument("--optimizer-checkpoint-interval", type=int, default=10)
    parser.add_argument(
        "--fixed-atom",
        type=int,
        action="append",
        default=[],
        help="One-based atom index held fixed by LINK; repeat as needed",
    )
    parser.add_argument(
        "--chart-lifecycle",
        action=argparse.BooleanOptionalAction,
        default=None,
    )
    parser.add_argument(
        "--convergence",
        choices=("normal", "tight", "geometry-seed"),
        default="normal",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help=(
            "Resume a validated LINK run, reusing complete points and completed "
            "terms of interrupted composite points"
        ),
    )
    parser.add_argument("--core-valence-exponential", action="store_true")
    parser.add_argument(
        "--approve-costly",
        action="store_true",
        help=(
            "Deprecated generic approval flag; it cannot replace authorization "
            "of the exact displayed launch-plan SHA-256"
        ),
    )
    parser.add_argument(
        "--authorize-launch-plan-sha256",
        default="",
        help="Authorize exactly the resource plan carrying this displayed SHA-256",
    )
    parser.add_argument(
        "--approve-basis-download",
        action="store_true",
        help="Authorize downloading a missing basis from Basis Set Exchange",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=300.0,
        help="Maximum seconds for the local ORACLE → SMITH workflow",
    )
    parser.add_argument(
        "--optimization-timeout",
        type=float,
        default=86400.0,
        help="Maximum seconds to monitor LINK after authorization",
    )
    parser.add_argument(
        "--backend-timeout",
        type=float,
        default=None,
        help="Maximum seconds for each individual external-QM backend job",
    )
    parser.add_argument(
        "--json", action="store_true", help="Print the final workflow state as JSON"
    )
    parser.add_argument(
        "--list-workflows",
        action="store_true",
        help="List the end-to-end scientific workflows proposed by Keymaker",
    )
    parser.add_argument(
        "--list-calculation-protocols",
        action="store_true",
        help="List every versioned calculation protocol available through Keymaker",
    )
    parser.add_argument(
        "--list-packages",
        action="store_true",
        help="List all packages and capabilities available to Keymaker",
    )
    parser.add_argument(
        "--package-registry-json",
        action="store_true",
        help="Print the machine-readable Keymaker package registry",
    )
    parser.add_argument(
        "--host-snapshot-json",
        action="store_true",
        help="Print this node's qualified scheduling snapshot",
    )
    parser.add_argument(
        "--doctor", action="store_true", help="Check Python runtime and MATRIX dependencies"
    )
    parser.add_argument(
        "--release-candidate",
        action="store_true",
        help="Build a read-only release-candidate report and stop",
    )
    parser.add_argument(
        "--release-gate-output",
        type=Path,
        help="Run the consolidated signed release gate into an empty evidence directory",
    )
    parser.add_argument("--release-gate-tag", default="")
    parser.add_argument("--release-gate-allowed-signers", type=Path)
    parser.add_argument("--release-gate-skip-tests", action="store_true")
    parser.add_argument("--release-gate-dry-run", action="store_true")
    parser.add_argument(
        "--release-registry",
        type=Path,
        default=Path.home() / ".config/matrix/release-index.json",
    )
    parser.add_argument(
        "--activate-release",
        default="",
        help="Atomically activate a registry-qualified release on every configured host",
    )
    parser.add_argument("--activate-release-dry-run", action="store_true")
    parser.add_argument(
        "--audit-config",
        action="store_true",
        help="Audit active profiles for obsolete aliases and paths without changing them",
    )
    parser.add_argument(
        "--preflight-runtime", action="store_true", help="Run the runtime doctor before a workflow"
    )
    parser.add_argument(
        "--require-runtime-doctor",
        action="store_true",
        help="Abort unless the runtime doctor passes",
    )
    parser.add_argument(
        "--maintenance", action="store_true", help="Run the safe MATRIX maintenance menu"
    )
    parser.add_argument("--maintenance-output", type=Path, help="JSON output path for maintenance")
    parser.add_argument(
        "--maintenance-skip-nodes", action="store_true", help="Skip maintenance SSH preflight"
    )
    parser.add_argument(
        "--refresh-hosts",
        action="store_true",
        help="Probe every configured remote for an existing Keymaker project",
    )
    parser.add_argument(
        "--suggest-request",
        metavar="WORKFLOW",
        help="Print an editable natural-language request for one workflow key",
    )
    parser.add_argument(
        "--command",
        nargs=argparse.REMAINDER,
        help="MATRIX CLI arguments to review and execute",
    )
    parser.add_argument(
        "--lcb26-query", action="store_true", help="Open the KEYMAKER LCB26 query menu"
    )
    parser.add_argument("--lcb26-root", type=Path)
    parser.add_argument("--lcb26-name")
    parser.add_argument("--lcb26-smiles")
    parser.add_argument("--lcb26-formula")
    parser.add_argument("--lcb26-dataset")
    parser.add_argument("--lcb26-element", action="append", default=[], metavar="SYMBOL[=COUNT]")
    parser.add_argument("--lcb26-ring-count", type=int)
    parser.add_argument("--lcb26-atom-count", type=int)
    parser.add_argument("--lcb26-image", type=Path)
    parser.add_argument(
        "--refine-structure", action="store_true", help="Refine an input structure with LCB26"
    )
    parser.add_argument("--refine-source", help="SMILES or XYZ path for refine structure")
    parser.add_argument("--refine-smiles")
    parser.add_argument("--refine-xyz", type=Path)
    parser.add_argument("--refine-lcb26-root", type=Path)
    parser.add_argument("--refine-output", type=Path)
    parser.add_argument("--refine-level", default="AUTO")
    parser.add_argument(
        "--refine-populations",
        choices=("qm", "empirical"),
        default="qm",
        help=(
            "ZAFF0 populations: paired CM5/Mayer QM data or the no-QM "
            "ORACLE electronegativity/Pauling fallback"
        ),
    )
    parser.add_argument("--refine-fragment-limit", type=int, default=5)
    parser.add_argument("--refine-threads", type=int)
    parser.add_argument(
        "--build-peptide",
        action="store_true",
        help="Build an amino-acid or peptide structure through ORACLE and LCB26",
    )
    parser.add_argument(
        "--radical-fragmentation",
        action="store_true",
        help="Run the Keymaker radical-fragmentation menu from matrix-reaction-network",
    )
    parser.add_argument("--fragmentation-source", type=Path)
    parser.add_argument("--fragmentation-output", type=Path, default=Path("keymaker-fragmentation"))
    parser.add_argument("--fragmentation-bde-csv", type=Path)
    parser.add_argument("--fragmentation-oracle-report", type=Path)
    parser.add_argument("--fragmentation-max-candidates", type=int, default=20)
    parser.add_argument("--peptide-sequence")
    parser.add_argument("--peptide-lcb26-root", type=Path)
    parser.add_argument("--peptide-output", type=Path)
    parser.add_argument("--peptide-n-terminus", default="amine")
    parser.add_argument("--peptide-c-terminus", default="carboxylic_acid")
    parser.add_argument("--peptide-conformation", default="fully_extended")
    parser.add_argument("--fit-validate-zaff", action="store_true", help="Run the approved ARCHITECT harmonic ZAFF fit")
    parser.add_argument("--fit-zaff-sparse-couplings", action="store_true", help="Run the approved one-at-a-time sparse coupling fit")
    parser.add_argument("--fit-xtb-hessian-scales", action="store_true", help="Run the approved xTB primitive-Hessian Pareto scaling")
    parser.add_argument("--fit-xtb-hessian-corpus", action="store_true", help="Run the approved whole-molecule LINK-XTB Hessian fit")
    parser.add_argument("--fit-b3lyp-mp2-hessian-corpus", action="store_true", help="Run the approved B3LYP/6-31+G* to MP2/def2-TZVP Hessian fit")
    parser.add_argument("--zaff4-nonlocal-fit", type=Path, metavar="REQUEST_JSON", help="Joint native local and nonlocal ZAFF4 calibration")
    parser.add_argument("--zaff4-prune-couplings", type=Path, metavar="REQUEST_JSON", help="Prune insignificant native couplings under observable and reference-jet gates")
    parser.add_argument("--zaff4-native-fit", type=Path, metavar="REQUEST_JSON", help="Build a native ARCHITECT ZAFF4 local candidate")
    parser.add_argument("--kinetics-molecular-qualification", type=Path, metavar="REQUEST_JSON", help="Validate same-level molecular rate qualification")
    parser.add_argument("--zaff-contact-field",type=Path,metavar="REQUEST_JSON",help="Construct or qualify a conservative saved-data contact field")
    parser.add_argument("--zaff-single-hole-reference",type=Path,metavar="REQUEST_JSON",help="Qualify fixed-geometry single-hole references with finite orbital searches")
    parser.add_argument("--bane-qualified-capture",type=Path,metavar="REQUEST_JSON",help="Integrate a qualified complete capture field")
    sparks = parser.add_mutually_exclusive_group()
    sparks.add_argument(
        "--sparks-response", nargs=argparse.REMAINDER, metavar="ARGS",
        help="Screen a saved continuum response with SPARKS (pass --help for its arguments)",
    )
    sparks.add_argument(
        "--sparks-photoelectron", nargs=argparse.REMAINDER, metavar="ARGS",
        help="Compute photoelectron lines from saved operators (pass --help for its arguments)",
    )
    parser.add_argument("--zaff-metal-cluster-adsorption", type=Path, metavar="REQUEST_JSON", help="Prepare rigid metal-cluster adsorption from a compiled field")
    parser.add_argument("--zaff-metal-cluster-adsorption-output", type=Path, metavar="OUTPUT_JSON")
    parser.add_argument("--zaff-positive-transverse", type=Path, metavar="REQUEST_JSON", help="Fit a five-Hessian positive native SAM response")
    parser.add_argument("--zaff4-internal-fit", type=Path, metavar="REQUEST_JSON", help="Fit internal quartics, complete asymptotics and regularize spurious native minima before normal modes")
    parser.add_argument("--kinetics-complete-crp", type=Path, metavar="REQUEST_JSON", help="Assemble and qualify the immutable complete E,J CRP protocol")
    parser.add_argument("--kinetics-tunneling", type=Path, metavar="REQUEST_JSON", help="Run native ESALC-I SCT/ZCT or Miller/HDCPT2 tunneling kinetics")
    parser.add_argument("--epoc-solvent-td", type=Path, metavar="REQUEST_JSON", help="Select TDA-DFT or full TD-DFT nonequilibrium solvent absorption")
    parser.add_argument("--sers", type=Path, metavar="REQUEST_JSON",
                        help="Calculate a Stokes SERS spectrum from existing GDV tensors")
    parser.add_argument("--epoc-solvent-scf", type=Path, metavar="REQUEST_JSON", help="Run approved ellipsoidal solvent SCF with an explicit electronic method and basis")
    parser.add_argument("--radiative-cascade", type=Path, metavar="REQUEST_JSON", help="Resume and complete a coherent radiative cascade on the selected remote host")
    parser.add_argument("--native-pes-variational", type=Path, metavar="REQUEST_JSON", help="Qualify a local state using complete native ZAFF potential grids")
    parser.add_argument("--link-dpcs3-bdpcs3", type=Path, metavar="REQUEST_JSON",
                        help="Run the approved DPCS3 optimization and BDPCS3 correction")
    parser.add_argument("--thermal-rovibrational", type=Path, metavar="REQUEST_JSON",
                        help="Calculate thermal rovibrational absorption from a saved TRINITY bundle")
    parser.add_argument("--lock-cut-pruning", type=Path, nargs=2, metavar=("REQUEST_JSON", "OUTPUT_DIR"),
                        help="Qualify LOCK cut-product pruning on a frozen surface")
    parser.add_argument("--trinity-nonpolynomial-kinetic", type=Path, metavar="REQUEST_JSON",
                        help="Freeze a TRINITY nonpolynomial kinetic plan")
    parser.add_argument("--trinity-hw-h31", type=Path, metavar="REQUEST_JSON",
                        help="Freeze a TRINITY Herman–Wallis and H31 qualification plan")
    parser.add_argument("--trinity-intensity-convergence", type=Path, nargs=2, metavar=("PLAN_JSON", "EVIDENCE_JSON"),
                        help="Qualify convergence from saved TRINITY intensity evidence")
    parser.add_argument(
        "--assemble-composite-rotational-input",
        type=Path,
        help="Assemble the approved BDPCS3 plus B3LYP rotational input from a JSON request",
    )
    parser.add_argument(
        "--list-protocols",
        action="store_true",
        help="List installed, versioned KEYMAKER scientific protocols",
    )
    parser.add_argument(
        "--explain-protocol",
        metavar="ID_OR_ALIAS",
        help="Show ownership, dependencies, gates and installed hash for one protocol",
    )
    parser.add_argument("--fast-xtb-evaluate", action="store_true", help="Evaluate resident MATRIX-GFN2 energy and gradient")
    parser.add_argument("--sf-tda-evaluate", action="store_true", help="Evaluate resident SF-TDA roots and gradients")
    parser.add_argument("--sf-tda-optimize", action="store_true", help="Optimize a resident SF-TDA state with LINK and APOC")
    parser.add_argument("--canonical-foundation", action="store_true", help="Run the pinned SWITCH, ORACLE and SMITH handoffs")
    parser.add_argument("--canonical-link-minimum", action="store_true", help="Run a pinned LINK minimum with resident MATRIX-GFN2")
    parser.add_argument("--canonical-apoc", action="store_true", help="Analyze a frozen compatible QM source with APOC")
    parser.add_argument("--canonical-architect", action="store_true", help="Run the pinned all-mode geminal-coupled ARCHITECT fit")
    parser.add_argument("--canonical-trinity-harmonic", action="store_true", help="Run the pinned TRINITY harmonic transform")
    parser.add_argument("--canonical-trinity-selective", action="store_true", help="Calculate isotope corrections from a frozen TRINITY F2/F3 job")
    parser.add_argument("--canonical-morpheus-msr-cached", action="store_true", help="Refine frozen MSR data with its cached isotope corrections")
    parser.add_argument("--canonical-morpheus-computed", action="store_true", help="Refine MSR data with computed TRINITY isotope corrections")
    parser.add_argument("--canonical-apoc-source", type=Path, help="QM file for APOC, frozen when the canonical plan is created")
    parser.add_argument("--canonical-include-architect", action="store_true", help="Include the geminal-coupled ARCHITECT fit")
    parser.add_argument("--canonical-architect-model", choices=("geminal-coupled", "gfn2-residual"), help="Choose the frozen ARCHITECT branch")
    parser.add_argument("--canonical-hessian-source", type=Path, help="Frozen reference Hessian source for TRINITY and ARCHITECT")
    parser.add_argument("--canonical-msr-source", type=Path, help="Frozen MSR input with explicit isotope corrections")
    parser.add_argument("--canonical-msr-computed", action="store_true", help="Use frozen MSR observations with computed TRINITY corrections")
    parser.add_argument("--canonical-computed-cubic-job", type=Path, help="Frozen complete same-method TRINITY SONIC F2/F3 job")
    parser.add_argument("--trinity-isotope-field-request", type=Path, help="Transform the full existing field for all requested isotopologues")
    parser.add_argument("--trinity-isotope-acquire", action="store_true", help="Acquire v4 composite isotope DeltaBvib through an approved TRINITY protocol")
    parser.add_argument("--trinity-chart-evidence-check", action="store_true", help="Validate frozen TRINITY electronic stencil and large-amplitude DVR evidence")
    parser.add_argument("--trinity-stencil-archive", type=Path)
    parser.add_argument("--trinity-stencil-manifest", type=Path)
    parser.add_argument("--trinity-large-amplitude-mode", type=int, action="append", default=[], help="One-based large-amplitude mode; repeat with a matching DVR report")
    parser.add_argument("--trinity-dvr-report", type=Path, action="append", default=[], help="DVR diagnostic JSON for the corresponding large-amplitude mode")
    parser.add_argument("--trinity-evidence-output", type=Path, help="Save the validated evidence record as JSON")
    parser.add_argument("--trinity-method", choices=("auto", "isotope_energy_gradient", "parent_analytic_hessian"), default="auto")
    parser.add_argument("--trinity-require-full-cubic", action="store_true", help="Require complete F3 coverage when selecting the isotope acquisition")
    parser.add_argument("--trinity-geometry", type=Path, help="Frozen SMITH XYZin geometry with GICs")
    parser.add_argument("--trinity-hessian", type=Path, help="Frozen v4 composite Hessian XYZin")
    parser.add_argument("--trinity-force-field", type=Path, help="Fitted v4 Delta(ZAFF) force field")
    parser.add_argument("--trinity-msr", type=Path, help="MSR isotope observations")
    parser.add_argument("--trinity-output-dir", type=Path, help="Directory for isotope correction artifacts")
    parser.add_argument("--trinity-step", type=float, default=0.02, help="Normal-coordinate displacement in sqrt(amu) bohr")
    parser.add_argument("--canonical-zaff-seed", type=Path, help="Frozen ZAFF seed for ARCHITECT")
    parser.add_argument("--canonical-status", action="store_true", help="Inspect the pinned toolchain handoffs")
    parser.add_argument("--resident-input", type=Path, help="XYZ or XYZin geometry for the resident evaluator")
    parser.add_argument("--resident-output", type=Path, help="JSON result for the resident evaluator")
    parser.add_argument("--resident-charge", type=int, default=0)
    parser.add_argument("--resident-multiplicity", type=int, help="Defaults to 1 for FAST_XTB and 2 for SF-TDA")
    parser.add_argument("--sf-tda-roots", type=int, default=3)
    parser.add_argument("--sf-tda-target-state", type=int, default=1, help="One-based spin-flip state to optimize")
    parser.add_argument("--sf-tda-max-steps", type=int, default=50)
    parser.add_argument("--zaff-hessian", type=Path)
    parser.add_argument("--fit-gfn2-residual-zaff", action="store_true", help="Fit an additive ZAFF correction to the resident GFN2 baseline")
    parser.add_argument("--refit-gfn2-morse-cubics", action="store_true", help="Refit QM Morse exponents against B3LYP normal-mode cubics")
    parser.add_argument("--zaff-computed-cubic-job", type=Path, help="Same-method TRINITY F2/F3 job for the base two-Morse field")
    parser.add_argument("--zaff-b3lyp-anharmonic-log", type=Path, help="B3LYP Freq=Anharm log with full normal-mode cubic constants")
    parser.add_argument("--zaff-cubic-refit-report", type=Path, help="Audit report for the QM Morse cubic refit")
    parser.add_argument("--optimize-gfn2-zaff", action="store_true", help="Optimize with resident GFN2-XTB + primitive Delta(ZAFF) through LINK")
    parser.add_argument("--zaff-field", type=Path, help="Fitted primitive Delta(ZAFF) field for the composite method")
    parser.add_argument("--run-hdcpt2-gfn2-zaff", action="store_true", help="Build GFN2-XTB F3/F4 on the composite F2 modes and solve HDCPT2")
    parser.add_argument("--hdcpt2-run-dir", type=Path, help="Directory for QFF stencils, fundamentals and effective x matrix")
    parser.add_argument("--hdcpt2-harmonic-mode", type=int, action="append", default=[], help="One-based harmonic-only mode; repeat as needed")
    parser.add_argument("--hdcpt2-temperature-kelvin", type=float)
    parser.add_argument("--hdcpt2-workers", type=int, default=1, help="Parallel GFN2 Hessian stencils")
    parser.add_argument("--gfn2-zaff-run-dir", type=Path, help="LINK output directory for the composite optimization")
    parser.add_argument("--gfn2-zaff-max-steps", type=int, default=50)
    parser.add_argument("--zaff-soft-mode-target-frequency-cm1", type=float, help="Replace one imaginary QM mode by this positive target curvature")
    parser.add_argument("--zaff-smith-xyzin", type=Path, help="Frozen best geometry G with SMITH primitives")
    parser.add_argument("--zaff-primitive-manifest", type=Path)
    parser.add_argument("--zaff-cm5", type=Path)
    parser.add_argument("--zaff-seed", type=Path)
    parser.add_argument("--zaff-fit-output", type=Path)
    parser.add_argument("--zaff-model", choices=("geminal-coupled",), default="geminal-coupled")
    parser.add_argument("--zaff-engine", default="gdv", help="Reference Hessian adapter, such as gdv or xyzin")
    parser.add_argument("--zaff-diagonal-fit", type=Path)
    parser.add_argument("--zaff-sparse-output", type=Path)
    parser.add_argument("--zaff-incremental-fit", type=Path,
                        help="Fit one-, two- and three-coordinate ZAFF cuts with shared equivalent parameters")
    parser.add_argument("--qualify-xh-spectrum", type=Path, help="Qualify a unified curvilinear XH spectrum from numerical evidence")
    parser.add_argument("--xh-radial-profiles", type=Path,
                        help="Construct inverse-distance XH profiles from K2/K3/K4 with fixed Morse depth")
    parser.add_argument("--zaff-stationarity-geometry", type=Path)
    parser.add_argument("--zaff-pareto-weights", type=Path, help="JSON profiles for adjustable frequency/overlap/diagonal descriptor weights")
    parser.add_argument("--xtb-reference-hessian", type=Path)
    parser.add_argument("--xtb-cartesian-hessian", type=Path)
    parser.add_argument("--xtb-primitive-manifest", type=Path)
    parser.add_argument("--xtb-oracle-topology", type=Path)
    parser.add_argument("--xtb-observables", type=Path)
    parser.add_argument("--xtb-scale-output", type=Path)
    parser.add_argument("--xtb-corpus-campaign", type=Path)
    parser.add_argument("--xtb-corpus-artifacts", type=Path)
    parser.add_argument("--xtb-corpus-output", type=Path)
    parser.add_argument("--b3lyp-corpus-campaign", type=Path)
    parser.add_argument("--b3lyp-mp2-output", type=Path)
    parser.add_argument(
        "--peptide-residue-state",
        action="append",
        default=[],
        metavar="POSITION=STATE",
    )
    return parser


def _run_saved_rovibrational_protocol(args: argparse.Namespace) -> int:
    from importlib import import_module
    from matrix_core import resolve_keymaker_protocol

    if args.lock_cut_pruning:
        protocol_id = "lock-lam-cut-pruning.v1"
        request, outdir = args.lock_cut_pruning
    elif args.trinity_nonpolynomial_kinetic:
        protocol_id = "trinity-nonpolynomial-kinetic.v1"
        request = args.trinity_nonpolynomial_kinetic
    elif args.trinity_hw_h31:
        protocol_id = "trinity-perturbative-hw-h31.v1"
        request = args.trinity_hw_h31
    else:
        protocol_id = "trinity-rovibrational-intensity-convergence.v1"
        request, evidence_path = args.trinity_intensity_convergence

    try:
        protocol = resolve_keymaker_protocol(protocol_id)
        if protocol.status != "approved":
            raise RuntimeError(f"Protocol {protocol_id} is unavailable for new work")
        execute = getattr(import_module(protocol.owner_api), protocol.action)
        if args.lock_cut_pruning:
            report = execute(request, outdir=outdir)
        else:
            payload = json.loads(request.read_text(encoding="utf-8"))
            if args.trinity_intensity_convergence:
                evidence = json.loads(evidence_path.read_text(encoding="utf-8"))
                report = execute(payload, evidence, protocol_sha256=protocol.sha256)
            else:
                report = execute(payload)
    except (ImportError, OSError, ValueError, RuntimeError, TypeError, KeyError) as error:
        print(f"Keymaker {protocol_id}: {error}", file=sys.stderr)
        return 2
    print(json.dumps(report, indent=2))
    if args.lock_cut_pruning:
        return 0 if report["passed"] else 1
    if args.trinity_intensity_convergence:
        return 0 if report["numerical_model_accepted"] else 1
    return 0


def run(argv: list[str] | None = None) -> int:
    arguments = sys.argv[1:] if argv is None else argv
    args = build_parser().parse_args(arguments)
    if args.zaff_metal_cluster_adsorption is not None:
        from matrix_core import resolve_keymaker_protocol
        from matrix_architect.metal_protocol import run_metal_cluster_adsorption_request
        try:
            protocol = resolve_keymaker_protocol("zaff-metal-cluster-adsorption.v1")
            if protocol.status != "approved" or (protocol.owner_api, protocol.action) != ("matrix_architect.metal_protocol", "run_metal_cluster_adsorption_request"):
                raise RuntimeError("metal-cluster protocol owner mismatch")
            result = run_metal_cluster_adsorption_request(args.zaff_metal_cluster_adsorption)
            result["keymaker_protocol_sha256"] = protocol.sha256
            rendered = json.dumps(result, indent=2, allow_nan=False)+"\n"
            if args.zaff_metal_cluster_adsorption_output is not None:
                args.zaff_metal_cluster_adsorption_output.parent.mkdir(parents=True, exist_ok=True)
                args.zaff_metal_cluster_adsorption_output.write_text(rendered)
            else:
                print(rendered, end="")
            return 0
        except (OSError, ValueError, KeyError, TypeError, RuntimeError) as error:
            print(f"Keymaker metal-cluster adsorption: {error}", file=sys.stderr)
            return 2
    if args.sparks_response is not None or args.sparks_photoelectron is not None:
        from importlib import import_module
        from matrix_core import load_keymaker_protocol_library

        if arguments[0] not in {"--sparks-response", "--sparks-photoelectron"}:
            print("Keymaker SPARKS: put the operation before its arguments", file=sys.stderr)
            return 2
        if args.sparks_response is not None:
            action = "sparks.continuum_response"
            owner_api = "matrix_sparks.response_cli"
            owner_args = args.sparks_response
        else:
            action = "sparks.photoelectron"
            owner_api = "matrix_sparks.photoelectron_cli"
            owner_args = args.sparks_photoelectron
        try:
            protocol = load_keymaker_protocol_library().resolve_action("prediction_assignment", action)
            if protocol.status != "approved" or (protocol.owner_api, protocol.action) != (owner_api, "main"):
                raise RuntimeError("SPARKS protocol owner mismatch")
            execute = import_module(owner_api).main
            return int(execute(owner_args) or 0)
        except (ImportError, OSError, ValueError, KeyError, RuntimeError) as error:
            print(f"Keymaker SPARKS: {error}", file=sys.stderr)
            return 2
    for source, target, protocol_id, owner, action in (
            (args.adiabatic_shift_analysis, args.adiabatic_shift_analysis_output,
             'sati-adiabatic-shift-analysis.v1', 'matrix_trinity.adiabatic_shift_analysis',
             'run_adiabatic_shift_analysis'),
            (args.ground_vpt2_control, args.ground_vpt2_control_output,
             'sati-ground-vpt2-control.v1', 'matrix_trinity.ground_vpt2_control',
             'prepare_ground_vpt2_control'),
            (args.planar_reference_audit, args.planar_reference_audit_output,
             'sati-planar-reference-audit.v1', 'matrix_trinity.planar_reference_audit',
             'run_planar_reference_audit')):
        if source is not None:
            try:
                import importlib
                from matrix_core import resolve_keymaker_protocol
                protocol = resolve_keymaker_protocol(protocol_id)
                if (protocol.owner_api, protocol.action) != (owner, action):
                    raise RuntimeError('SATI analysis/preparation owner differs')
                if target is None:
                    raise ValueError('the corresponding output path is required')
                result = getattr(importlib.import_module(owner), action)(json.loads(source.read_text()))
                result['keymaker_protocol_sha256'] = protocol.sha256
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
                return 0
            except (ImportError, OSError, ValueError, KeyError, RuntimeError, subprocess.SubprocessError) as error:
                print(f'Keymaker SATI analysis/preparation: {error}', file=sys.stderr)
                return 2
    if args.spectral_preanalysis is not None:
        try:
            from matrix_core import resolve_keymaker_protocol
            request=json.loads(args.spectral_preanalysis.read_text())
            schema=request.get('schema')
            if schema=='matrix.sati.spectral_preanalysis_request.v1':
                from matrix_trinity.vibronic_spectral_preanalysis import run_spectral_preanalysis
                owner='matrix_trinity.vibronic_spectral_preanalysis';protocol_id='sati-spectral-preanalysis.v1'
            elif schema=='matrix.trinity.spectral_preanalysis_request.v1':
                from matrix_trinity.vibrational_spectral_preanalysis import run_spectral_preanalysis
                owner='matrix_trinity.vibrational_spectral_preanalysis';protocol_id='trinity-spectral-preanalysis.v1'
            else:raise ValueError('identified SATI or TRINITY preanalysis request required')
            protocol=resolve_keymaker_protocol(protocol_id)
            if (protocol.owner_api,protocol.action)!=(owner,'run_spectral_preanalysis'):
                raise RuntimeError('spectral preanalysis owner differs')
            if args.spectral_preanalysis_output is None:raise ValueError('--spectral-preanalysis-output is required')
            result=run_spectral_preanalysis(request);result['keymaker_protocol_sha256']=protocol.sha256
            args.spectral_preanalysis_output.parent.mkdir(parents=True,exist_ok=True)
            args.spectral_preanalysis_output.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
            return 0
        except (ImportError,OSError,ValueError,KeyError,RuntimeError,MemoryError) as error:
            print(f'Keymaker spectral preanalysis: {error}',file=sys.stderr)
            return 2
    if args.mc_reference is not None:
        try:
            from matrix_qm.multireference_reference_workflow import run_multireference_reference_workflow
            if args.mc_reference_output is None:
                raise ValueError('--mc-reference-output is required')
            result = run_multireference_reference_workflow(json.loads(args.mc_reference.read_text()))
            args.mc_reference_output.parent.mkdir(parents=True, exist_ok=True)
            args.mc_reference_output.write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
            return 0
        except (ImportError, OSError, ValueError, KeyError, RuntimeError, MemoryError) as error:
            print(f'Keymaker MC reference: {error}', file=sys.stderr)
            return 2
    if args.mc_embedding is not None:
        try:
            from matrix_qm.multireference_embedding_workflow import run_multireference_embedding_workflow
            if args.mc_embedding_output is None:
                raise ValueError('--mc-embedding-output is required')
            result = run_multireference_embedding_workflow(json.loads(args.mc_embedding.read_text()))
            result['schema'] = 'matrix.qm.multireference_embedding_result.v1'
            args.mc_embedding_output.parent.mkdir(parents=True, exist_ok=True)
            args.mc_embedding_output.write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
            return 0
        except (ImportError, OSError, ValueError, KeyError, RuntimeError, MemoryError) as error:
            print(f'Keymaker MC embedding: {error}', file=sys.stderr)
            return 2
    if args.analytic_dvr_fit is not None:
        try:
            from matrix_core import resolve_keymaker_protocol
            from matrix_dvr.analytic_surface import run_analytic_surface_request
            specification = json.loads(args.analytic_dvr_fit.read_text())
            extended = specification.get('family') in {'even_rational_6_4', 'even_piecewise_c2'}
            protocol = resolve_keymaker_protocol('dvr-sparse-analytic-fit.v2' if extended else 'dvr-sparse-analytic-fit.v1')
            if (protocol.owner_api, protocol.action) != ('matrix_dvr.analytic_surface', 'run_analytic_surface_request'):
                raise RuntimeError('analytic DVR fit protocol owner mismatch')
            print(run_analytic_surface_request(args.analytic_dvr_fit))
            return 0
        except (ImportError, OSError, ValueError, KeyError, RuntimeError) as error:
            print(f'Keymaker analytic DVR fit: {error}', file=sys.stderr)
            return 2
    if args.relaxed_scan_continuation is not None:
        try:
            from matrix_link.scan_restart import prepare_relaxed_scan_continuation
            if args.scan_continuation_output is None:
                raise ValueError("--scan-continuation-output is required")
            result = prepare_relaxed_scan_continuation(json.loads(args.relaxed_scan_continuation.read_text()))
            args.scan_continuation_output.parent.mkdir(parents=True, exist_ok=True)
            args.scan_continuation_output.write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
            return 0
        except (ImportError, OSError, ValueError, KeyError, RuntimeError) as error:
            print(f'Keymaker LINK scan continuation: {error}', file=sys.stderr)
            return 2
    if args.relaxed_dvr_path is not None:
        try:
            from matrix_core import resolve_keymaker_protocol
            from matrix_trinity.relaxed_dvr_path_workflow import run_relaxed_dvr_path_workflow
            if args.dvr_path_output is None:
                raise ValueError("--dvr-path-output is required")
            protocol = resolve_keymaker_protocol('sati-relaxed-dvr-path.v1')
            if (protocol.owner_api, protocol.action) != ('matrix_trinity.relaxed_dvr_path_workflow', 'run_relaxed_dvr_path_workflow'):
                raise RuntimeError('relaxed DVR protocol owner mismatch')
            result = run_relaxed_dvr_path_workflow(json.loads(args.relaxed_dvr_path.read_text()),
                prepare_only=args.dvr_path_prepare_only, report_only=args.dvr_path_report_only)
            result['schema'] = 'matrix.trinity.relaxed_dvr_path_result.v1'
            args.dvr_path_output.parent.mkdir(parents=True, exist_ok=True)
            args.dvr_path_output.write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
            return 0
        except (ImportError, OSError, ValueError, KeyError, RuntimeError, MemoryError) as error:
            print(f'Keymaker relaxed DVR path: {error}', file=sys.stderr)
            return 2
    if args.coupled_thermal_vibronic is not None:
        try:
            from matrix_core import load_keymaker_protocol_library
            from matrix_trinity.coupled_thermal_workflow import run_coupled_thermal_workflow
            if args.coupled_thermal_output is None:
                raise ValueError("--coupled-thermal-output is required")
            request = json.loads(args.coupled_thermal_vibronic.read_text())
            if request.get('schema')=='matrix.sati.portable_thermal_task.v1':
                from matrix_trinity.portable_thermal_quadrature import run_portable_thermal_quadrature
                owner=run_portable_thermal_quadrature
                expected=('matrix_trinity.portable_thermal_quadrature','run_portable_thermal_quadrature')
                protocol_id='sati-portable-thermal-quadrature.v1'
            elif request.get('schema')=='matrix.trinity.thermal_channel_task.v1':
                from matrix_trinity.correlated_thermal_workflow import run_thermal_channel_task
                owner=run_thermal_channel_task
                expected=('matrix_trinity.correlated_thermal_workflow','run_thermal_channel_task')
                protocol_id='sati-thermal-channel-tasks.v1'
            elif request.get('schema') in {'matrix.trinity.coupled_thermal_request.v18','matrix.trinity.coupled_thermal_request.v19'}:
                from matrix_trinity.independent_reference_workflow import run_independent_reference_workflow
                owner=run_independent_reference_workflow
                expected=('matrix_trinity.independent_reference_workflow','run_independent_reference_workflow')
                protocol_id='sati-coupled-thermal-vibronic.'+request['schema'].rsplit('.',1)[1]
            elif request.get('schema') in {'matrix.trinity.coupled_thermal_request.v9','matrix.trinity.coupled_thermal_request.v10','matrix.trinity.coupled_thermal_request.v11','matrix.trinity.coupled_thermal_request.v12','matrix.trinity.coupled_thermal_request.v14','matrix.trinity.coupled_thermal_request.v15'}:
                from matrix_trinity.thermal_tensor_response import run_tensor_thermal_workflow
                owner=run_tensor_thermal_workflow
                expected=('matrix_trinity.thermal_tensor_response','run_tensor_thermal_workflow')
                protocol_id='sati-coupled-thermal-vibronic.'+request['schema'].rsplit('.',1)[1]
            elif request.get('schema') in {'matrix.trinity.coupled_thermal_request.v4','matrix.trinity.coupled_thermal_request.v5','matrix.trinity.coupled_thermal_request.v6','matrix.trinity.coupled_thermal_request.v7','matrix.trinity.coupled_thermal_request.v8','matrix.trinity.coupled_thermal_request.v13'}:
                from matrix_trinity.correlated_thermal_workflow import run_correlated_thermal_workflow
                owner = run_correlated_thermal_workflow
                expected = ('matrix_trinity.correlated_thermal_workflow', 'run_correlated_thermal_workflow')
                protocol_id = 'sati-coupled-thermal-vibronic.'+request['schema'].rsplit('.',1)[1]
            elif request.get('schema') in {'matrix.trinity.coupled_thermal_request.v2','matrix.trinity.coupled_thermal_request.v3','matrix.trinity.coupled_thermal_request.v16','matrix.trinity.coupled_thermal_request.v17'}:
                from matrix_trinity.coupled_extended_workflow import run_extended_thermal_workflow
                owner = run_extended_thermal_workflow
                expected = ('matrix_trinity.coupled_extended_workflow', 'run_extended_thermal_workflow')
                protocol_id = 'sati-coupled-thermal-vibronic.'+request['schema'].rsplit('.',1)[1]
            else:
                owner = run_coupled_thermal_workflow
                expected = ('matrix_trinity.coupled_thermal_workflow', 'run_coupled_thermal_workflow')
                protocol_id = 'sati-coupled-thermal-vibronic.v1'
            protocol = load_keymaker_protocol_library().resolve(protocol_id)
            if (protocol.owner_api, protocol.action) != expected:
                raise RuntimeError("coupled thermal protocol owner mismatch")
            if args.coupled_thermal_checkpoints is not None:
                if request.get('schema') not in {'matrix.trinity.coupled_thermal_request.v4','matrix.trinity.coupled_thermal_request.v5','matrix.trinity.coupled_thermal_request.v6','matrix.trinity.coupled_thermal_request.v7','matrix.trinity.coupled_thermal_request.v8','matrix.trinity.coupled_thermal_request.v9','matrix.trinity.coupled_thermal_request.v10','matrix.trinity.coupled_thermal_request.v11','matrix.trinity.coupled_thermal_request.v12','matrix.trinity.coupled_thermal_request.v13','matrix.trinity.coupled_thermal_request.v14','matrix.trinity.coupled_thermal_request.v15','matrix.trinity.coupled_thermal_request.v16','matrix.trinity.coupled_thermal_request.v17','matrix.trinity.coupled_thermal_request.v18','matrix.trinity.coupled_thermal_request.v19','matrix.trinity.thermal_channel_task.v1','matrix.sati.portable_thermal_task.v1'}:
                    raise ValueError('thermal checkpoints require the v4/v5/v6/v7/v8/v9/v10/v11/v12/v13/v14 full-initial-trace owner')
                result = owner(request,checkpoint_directory=args.coupled_thermal_checkpoints)
            else:
                result = owner(request)
            result["keymaker_protocol_sha256"] = protocol.sha256
            args.coupled_thermal_output.parent.mkdir(parents=True, exist_ok=True)
            args.coupled_thermal_output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
            return 0
        except (ImportError, OSError, ValueError, KeyError, RuntimeError, MemoryError) as error:
            print(f"Keymaker coupled thermal vibronic: {error}", file=sys.stderr)
            return 2
    if args.solution_spectroscopy is not None:
        from matrix_core import load_keymaker_protocol_library
        from matrix_seraph.solution_protocol import run_solution_protocol
        try:
            if args.solution_output is None:
                raise ValueError("--solution-output is required")
            protocol = load_keymaker_protocol_library().resolve_action(
                "prediction_assignment", "seraph.solution_spectroscopy")
            if protocol.status != "approved" or (protocol.owner_api, protocol.action) != (
                    "matrix_seraph.solution_protocol", "run_solution_protocol"):
                raise RuntimeError("solution spectroscopy protocol owner mismatch")
            request = json.loads(args.solution_spectroscopy.read_text())
            result = run_solution_protocol(request, directory=args.solution_directory)
            result["keymaker_protocol_sha256"] = protocol.sha256
            args.solution_output.parent.mkdir(parents=True, exist_ok=True)
            args.solution_output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
            return 0
        except (ImportError, OSError, ValueError, KeyError, RuntimeError) as error:
            print(f"Keymaker solution spectroscopy: {error}", file=sys.stderr)
            return 2
    if args.photophysical_rate_request:
        from matrix_core import load_keymaker_protocol_library
        from matrix_trinity import photophysical_protocols as owner
        try:
            request = json.loads(args.photophysical_rate_request.read_text())
            manifest = load_keymaker_protocol_library().resolve_action(
                "prediction_assignment", "sati.rates."+str(request.get("process", "")))
            if manifest.status != "approved" or manifest.owner_api != "matrix_trinity.photophysical_protocols":
                raise RuntimeError("Photophysical protocol owner mismatch")
            result = getattr(owner, manifest.action)(request)
            result["protocol_id"] = manifest.protocol_id
            status = 0
        except owner.MissingPhotophysicalCapability as error:
            result = error.report
            status = 2
        except (OSError, ValueError, KeyError, RuntimeError) as error:
            result = dict(status="blocked_invalid_photophysical_request", message=str(error), submitted_jobs=0)
            status = 2
        if args.photophysical_rate_plan:
            args.photophysical_rate_plan.parent.mkdir(parents=True, exist_ok=True)
            args.photophysical_rate_plan.write_text(json.dumps(result, indent=2)+"\n")
        print(json.dumps(result, indent=2))
        return status
    if sum((args.std2_spectrum, args.std2_optimize, args.std2_hessian)) > 1:
        print("Keymaker: select one std2 operation")
        return 2
    if args.std2_optimize or args.std2_hessian:
        return _run_std2_geometry(args)
    if args.std2_spectrum:
        return _run_std2_spectrum(args)
    if args.backend == "std2":
        print("Keymaker: std2 currently requires --std2-spectrum and an external Molden reference")
        return 2
    canonical_operations = (
        args.canonical_foundation, args.canonical_link_minimum, args.canonical_apoc,
        args.canonical_architect, args.canonical_trinity_harmonic,
        args.canonical_trinity_selective, args.canonical_morpheus_msr_cached,
        args.canonical_morpheus_computed, args.canonical_status,
    )
    if sum((bool(args.zaff_single_hole_reference),bool(args.qualify_xh_spectrum),bool(args.xh_radial_profiles),bool(args.zaff_incremental_fit),bool(args.zaff_contact_field),bool(args.bane_qualified_capture),bool(args.kinetics_complete_crp), bool(args.kinetics_tunneling), bool(args.kinetics_molecular_qualification), bool(args.epoc_solvent_td), bool(args.epoc_solvent_scf), bool(args.sers), bool(args.zaff_positive_transverse), bool(args.zaff4_internal_fit), bool(args.zaff4_nonlocal_fit), bool(args.zaff4_prune_couplings), bool(args.zaff4_native_fit), bool(args.native_pes_variational), bool(args.trinity_isotope_acquire), bool(args.trinity_isotope_field_request), bool(args.trinity_chart_evidence_check),
            bool(args.link_dpcs3_bdpcs3), bool(args.radiative_cascade),
            bool(args.thermal_rovibrational), bool(args.lock_cut_pruning),
            bool(args.trinity_nonpolynomial_kinetic), bool(args.trinity_hw_h31),
            bool(args.trinity_intensity_convergence), bool(args.assemble_composite_rotational_input),
            bool(any(canonical_operations)))) > 1:
        if args.trinity_isotope_acquire and any(canonical_operations):
            print("Keymaker: select one TRINITY acquisition or canonical toolchain operation")
        else:
            print("Keymaker: select one TRINITY action or canonical toolchain operation")
        return 2
    if args.link_dpcs3_bdpcs3 or args.radiative_cascade or args.thermal_rovibrational:
        from importlib import import_module
        from matrix_core import load_keymaker_protocol_library

        if args.link_dpcs3_bdpcs3:
            menu, action, request = "exploitation", "link.dpcs3_bdpcs3", args.link_dpcs3_bdpcs3
            expected = ("matrix_link.bdpcs3", "run_dpcs3_bdpcs3_request")
        elif args.radiative_cascade:
            menu, action, request = "prediction_assignment", "trinity.radiative_cascade", args.radiative_cascade
            expected = ("matrix_trinity.cascade_workflow", "run_cascade_workflow")
        else:
            menu = "prediction_assignment"
            action, request = "lock.thermal_rovibrational_absorption", args.thermal_rovibrational
            expected = ("matrix_rovib.thermal_rovibrational_workflow", "run_thermal_rovibrational_workflow")
        try:
            protocol = load_keymaker_protocol_library().resolve_action(menu, action)
            if protocol.status != "approved" or (protocol.owner_api, protocol.action) != expected:
                raise RuntimeError(f"Protocol owner mismatch for {action}")
            report = getattr(import_module(expected[0]), expected[1])(request)
        except (ImportError, OSError, ValueError, RuntimeError, KeyError, MemoryError, AssertionError) as error:
            print(f"Keymaker {action}: {error}", file=sys.stderr)
            return 2
        print(json.dumps(report, indent=2))
        if args.link_dpcs3_bdpcs3:
            return 0 if report["status"] == "completed" else 2
        if args.radiative_cascade:
            return 0 if report["complete"] else 2
        return 0
    if (
        args.lock_cut_pruning or args.trinity_nonpolynomial_kinetic or args.trinity_hw_h31
        or args.trinity_intensity_convergence
    ):
        return _run_saved_rovibrational_protocol(args)
    if args.trinity_isotope_field_request is not None:
        from matrix_core import load_keymaker_protocol_library
        from matrix_trinity.isotope_field import transform_isotope_field_request

        try:
            protocol = load_keymaker_protocol_library().resolve_action(
                "prediction_assignment", "trinity.transform_isotope_field"
            )
            if protocol.status != "approved" or (protocol.owner_api, protocol.action) != (
                "matrix_trinity.isotope_field", "transform_isotope_field_request"
            ):
                raise RuntimeError("isotope field transformation protocol is not approved")
            result = transform_isotope_field_request(args.trinity_isotope_field_request)
        except (OSError, RuntimeError, ValueError, KeyError, TypeError) as exc:
            print(f"Keymaker: isotope field transformation failed: {exc}")
            return 1
        print(json.dumps({"isotope_fields": str(result)}, indent=2))
        return 0
    if args.kinetics_complete_crp is not None:
        from matrix_core import load_keymaker_protocol_library
        from matrix_kinetics.complete_crp import run_complete_crp_request
        try:
            protocol = load_keymaker_protocol_library().resolve_action(
                "prediction_assignment", "kinetics.complete_crp"
            )
            if protocol.status != "approved" or (protocol.owner_api, protocol.action) != (
                "matrix_kinetics.complete_crp", "run_complete_crp_request"
            ):
                raise RuntimeError("complete CRP owner protocol is not approved")
            result = run_complete_crp_request(args.kinetics_complete_crp)
        except (OSError, RuntimeError, ValueError, KeyError, TypeError, ImportError, MemoryError, FloatingPointError) as exc:
            print(f"Keymaker complete CRP: {exc}")
            return 1
        print(json.dumps(result, indent=2))
        return 0
    if args.kinetics_tunneling is not None:
        from matrix_core import load_keymaker_protocol_library
        from matrix_kinetics.tunneling_workflow import run_advanced_tunneling_request
        try:
            request = json.loads(args.kinetics_tunneling.read_text())
            protocol = load_keymaker_protocol_library().resolve_action(
                "prediction_assignment", "kinetics.advanced_tunneling", options={"method": request["method"]}
            )
            if protocol.status != "approved" or (protocol.owner_api, protocol.action) != (
                "matrix_kinetics.tunneling_workflow", "run_advanced_tunneling_request"
            ):
                raise RuntimeError("advanced tunneling owner protocol is not approved")
            result = run_advanced_tunneling_request(args.kinetics_tunneling)
        except (OSError, RuntimeError, ValueError, KeyError, TypeError, ImportError, MemoryError, FloatingPointError) as exc:
            print(f"Keymaker tunneling: {exc}")
            return 1
        print(json.dumps(result, indent=2))
        return 0
    if args.epoc_solvent_td is not None:
        from matrix_core import load_keymaker_protocol_library
        from matrix_epoc.solvent_td_protocol import run_ellipsoidal_td_protocol
        try:
            request = json.loads(args.epoc_solvent_td.read_text())
            protocol = load_keymaker_protocol_library().resolve_action(
                "prediction_assignment", "epoc.solvent_td", options={"response_model": request["response_model"]}
            )
            if protocol.status != "approved" or (protocol.owner_api, protocol.action) != (
                "matrix_epoc.solvent_td_protocol", "run_ellipsoidal_td_protocol"
            ):
                raise RuntimeError("TDA/TD-DFT solvent adapter is not yet approved: numerical qualification required")
            result = run_ellipsoidal_td_protocol(args.epoc_solvent_td)
        except (OSError, RuntimeError, ValueError, KeyError, TypeError, ImportError) as exc:
            print(f"Keymaker solvent TD-DFT: {exc}")
            return 1
        print(json.dumps(result, indent=2))
        return 0
    if args.sers is not None:
        from matrix_core import load_keymaker_protocol_library
        from matrix_trinity.sers import run_sers_protocol

        try:
            protocol = load_keymaker_protocol_library().resolve_action(
                "prediction_assignment", "trinity.sers"
            )
            if protocol.status != "approved" or (protocol.owner_api, protocol.action) != (
                "matrix_trinity.sers", "run_sers_protocol"
            ):
                raise RuntimeError("TRINITY SERS owner protocol mismatch")
            result = run_sers_protocol(args.sers)
        except (OSError, RuntimeError, ValueError, KeyError, TypeError, ImportError) as exc:
            print(f"Keymaker SERS: {exc}", file=sys.stderr)
            return 2
        print(json.dumps(result, indent=2))
        return 0
    if args.epoc_solvent_scf is not None:
        from matrix_core import load_keymaker_protocol_library
        from matrix_epoc.solvent_scf_protocol import run_ellipsoidal_scf_protocol
        try:
            protocol = load_keymaker_protocol_library().resolve_action("prediction_assignment", "epoc.solvent_scf")
            if protocol.status != "approved" or (protocol.owner_api, protocol.action) != (
                "matrix_epoc.solvent_scf_protocol", "run_ellipsoidal_scf_protocol"
            ):
                raise RuntimeError("EPOC solvent SCF owner protocol mismatch")
            result = run_ellipsoidal_scf_protocol(args.epoc_solvent_scf)
        except (OSError, RuntimeError, ValueError, KeyError, TypeError, ImportError) as exc:
            print(f"Keymaker solvent SCF: {exc}")
            return 1
        print(json.dumps(result, indent=2))
        return 0
    if args.trinity_chart_evidence_check:
        from matrix_core import load_keymaker_protocol_library
        from matrix_trinity.keymaker_chart_evidence import validate_chart_evidence

        try:
            protocol = load_keymaker_protocol_library().resolve_action(
                "prediction_assignment", "trinity.validate_chart_evidence"
            )
            if protocol.status != "approved" or (
                protocol.owner_api, protocol.action
            ) != ("matrix_trinity.keymaker_chart_evidence", "validate_chart_evidence"):
                raise RuntimeError("TRINITY chart evidence protocol is not approved or routed correctly")
            result = validate_chart_evidence(
                archive=args.trinity_stencil_archive,
                manifest=args.trinity_stencil_manifest,
                large_amplitude_modes=tuple(mode - 1 for mode in args.trinity_large_amplitude_mode),
                dvr_reports=tuple(args.trinity_dvr_report),
            )
            result["protocol_sha256"] = protocol.sha256
            if args.trinity_evidence_output is not None:
                from .atomic_io import atomic_json_write
                atomic_json_write(args.trinity_evidence_output, result)
        except (OSError, RuntimeError, ValueError, KeyError, tarfile.TarError) as exc:
            print(f"Keymaker: TRINITY chart evidence failed: {exc}")
            return 1
        print(json.dumps(result, indent=2, sort_keys=True))
        return 0
    if args.trinity_isotope_acquire:
        from matrix_gui.isotope_acquisition import acquire_isotope_deltabvib

        required = {
            "--trinity-geometry": args.trinity_geometry,
            "--trinity-hessian": args.trinity_hessian,
            "--trinity-force-field": args.trinity_force_field,
            "--trinity-msr": args.trinity_msr,
            "--trinity-output-dir": args.trinity_output_dir,
        }
        missing = [name for name, value in required.items() if value is None]
        if missing:
            print(f"Keymaker: missing TRINITY inputs: {', '.join(missing)}")
            return 2
        try:
            result = acquire_isotope_deltabvib(
                geometry_path=args.trinity_geometry,
                hessian_path=args.trinity_hessian,
                force_field_path=args.trinity_force_field,
                msr_path=args.trinity_msr,
                output_dir=args.trinity_output_dir,
                method=args.trinity_method,
                step_sqrt_amu_bohr=args.trinity_step,
                require_full_cubic=args.trinity_require_full_cubic,
            )
        except (OSError, RuntimeError, ValueError) as exc:
            print(f"Keymaker: TRINITY acquisition failed: {exc}")
            return 1
        print(json.dumps({"isotope_deltabvib": str(result)}, indent=2))
        return 0
    if any(canonical_operations):
        if sum(canonical_operations) != 1:
            print("Keymaker: select one canonical toolchain operation")
            return 2
        if args.project_root is None:
            print("Keymaker: canonical toolchain requires --project-root")
            return 2
        from .owner_engines.keymaker_pipeline import KeymakerPipeline

        try:
            pipeline = KeymakerPipeline(args.project_root)
            if args.canonical_foundation:
                if args.structure is not None:
                    from matrix_core import toolchain_artifact

                    external = (
                        [toolchain_artifact(
                            args.canonical_apoc_source,
                            schema="matrix.qm.apoc_source.v1", owner="QM",
                        )]
                        if args.canonical_apoc_source is not None else []
                    )
                    if args.canonical_hessian_source is not None:
                        external.append(toolchain_artifact(
                            args.canonical_hessian_source,
                            schema="matrix.qm.hessian.v1", owner="QM",
                        ))
                    if args.canonical_msr_source is not None:
                        external.append(toolchain_artifact(
                            args.canonical_msr_source,
                            schema=(
                                "matrix.morpheus.microwave_observations.v1"
                                if args.canonical_msr_computed else "matrix.morpheus.msr_input.v1"
                            ), owner="MORPHEUS",
                        ))
                    if args.canonical_msr_computed:
                        if args.canonical_msr_source is None or args.canonical_computed_cubic_job is None:
                            raise ValueError("computed MSR route requires --canonical-msr-source and --canonical-computed-cubic-job")
                        external.extend((
                            toolchain_artifact(
                                args.structure,
                                schema="matrix.morpheus.structural_reference.v1", owner="MORPHEUS",
                            ),
                            toolchain_artifact(
                                args.canonical_computed_cubic_job,
                                schema="matrix.trinity.computed_cubic_job.v1", owner="TRINITY",
                            ),
                        ))
                    if args.canonical_zaff_seed is not None:
                        external.append(toolchain_artifact(
                            args.canonical_zaff_seed,
                            schema="matrix.zaff.field.v1", owner="ZAFF",
                        ))
                    pipeline.prepare_canonical_toolchain(
                        molecular_source=args.structure, external_artifacts=external,
                        include_architect=(
                            args.canonical_architect_model.replace("-", "_")
                            if args.canonical_architect_model else args.canonical_include_architect
                        ),
                        cached_msr=args.canonical_msr_source is not None and not args.canonical_msr_computed,
                    )
                elif not pipeline.canonical_toolchain_path.is_file():
                    raise ValueError("--canonical-foundation requires --structure for a new plan")
                status = pipeline.run_canonical_foundation()
            elif args.canonical_link_minimum:
                status = pipeline.run_canonical_link_minimum(
                    charge=args.charge, multiplicity=args.multiplicity,
                    max_steps=args.max_steps,
                )
            elif args.canonical_apoc:
                status = pipeline.run_canonical_apoc()
            elif args.canonical_architect:
                status = pipeline.run_canonical_architect()
            elif args.canonical_trinity_harmonic:
                status = pipeline.run_canonical_trinity_harmonic()
            elif args.canonical_trinity_selective:
                status = pipeline.run_canonical_trinity_selective()
            elif args.canonical_morpheus_msr_cached:
                status = pipeline.run_canonical_morpheus_msr_cached()
            elif args.canonical_morpheus_computed:
                status = pipeline.run_canonical_morpheus_computed()
            else:
                status = pipeline.canonical_toolchain_status()
        except (OSError, RuntimeError, ValueError) as exc:
            print(f"Keymaker: canonical toolchain failed: {exc}")
            return 1
        print(json.dumps(status, indent=2, sort_keys=True))
        return 0
    if args.zaff4_prune_couplings:
        from matrix_core import load_keymaker_protocol_library
        from matrix_architect.native_coupling_pruning import run_native_coupling_pruning
        try:
            manifest=load_keymaker_protocol_library().resolve_action("prediction_assignment","architect.prune_native_couplings")
            if manifest.status!="approved" or manifest.owner_api!="matrix_architect.native_coupling_pruning":raise RuntimeError("native pruning owner mismatch")
            result=run_native_coupling_pruning(args.zaff4_prune_couplings)
        except (OSError,ValueError,RuntimeError,MemoryError) as error:
            print(f"Keymaker coupling pruning: {error}");return 1
        print(json.dumps(result,indent=2));return 0 if result["reduction_accepted"] else 1
    if args.zaff4_nonlocal_fit:
        from matrix_core import load_keymaker_protocol_library
        from matrix_architect.native_nonlocal_fit import run_native_nonlocal_protocol
        try:
            request_schema=json.loads(args.zaff4_nonlocal_fit.read_text()).get("schema")
            route="architect.native_zaff4_nonlocal_regularized" if request_schema=="matrix.architect.zaff4_nonlocal_request.v3" else "architect.native_zaff4_nonlocal_stable" if request_schema=="matrix.architect.zaff4_nonlocal_request.v2" else "architect.native_zaff4_nonlocal"
            manifest=load_keymaker_protocol_library().resolve_action("prediction_assignment",route)
            if manifest.status!="approved" or (manifest.owner_api,manifest.action)!=("matrix_architect.native_nonlocal_fit","run_native_nonlocal_protocol"):
                raise RuntimeError("joint ZAFF4 owner protocol mismatch")
            result=run_native_nonlocal_protocol(args.zaff4_nonlocal_fit)
        except (OSError,ValueError,RuntimeError,MemoryError) as error:
            print(f"Keymaker joint ZAFF4: {error}");return 1
        print(json.dumps(result,indent=2));return 0 if result["local_and_nonlocal_gates_passed"] else 1
    if args.kinetics_molecular_qualification:
        from matrix_core import load_keymaker_protocol_library
        from matrix_kinetics.molecular_qualification import run_molecular_qualification
        try:
            manifest=load_keymaker_protocol_library().resolve_action("prediction_assignment","kinetics.molecular_qualification")
            if manifest.status!="approved" or (manifest.owner_api,manifest.action)!=("matrix_kinetics.molecular_qualification","run_molecular_qualification"):
                raise RuntimeError("molecular qualification owner protocol mismatch")
            result=run_molecular_qualification(args.kinetics_molecular_qualification)
        except (OSError,ValueError,RuntimeError) as error:
            print(f"Keymaker molecular qualification: {error}");return 1
        print(json.dumps(result,indent=2));return 0 if result["qualified"] else 1
    if args.zaff_single_hole_reference:
        from matrix_core import load_keymaker_protocol_library
        from matrix_architect.reference_gate import run_single_hole_reference_protocol
        try:
            manifest=load_keymaker_protocol_library().resolve_action(
                "prediction_assignment","architect.qualify_single_hole_reference")
            if manifest.status!="approved" or (manifest.owner_api,manifest.action)!=(
                    "matrix_architect.reference_gate","run_single_hole_reference_protocol"):
                raise RuntimeError("single-hole reference owner protocol mismatch")
            result=run_single_hole_reference_protocol(args.zaff_single_hole_reference)
        except (OSError,ValueError,RuntimeError,MemoryError) as error:
            print(f"Keymaker electronic reference: {error}");return 1
        print(json.dumps(result,indent=2));return 0 if result["qualified"] else 1
    if args.zaff_contact_field or args.bane_qualified_capture:
        from matrix_core import load_keymaker_protocol_library
        field_mode=bool(args.zaff_contact_field)
        if field_mode:
            from matrix_architect.contact_field_protocol import run_contact_field_protocol as execute
            route="architect.contact_field";expected=("matrix_architect.contact_field_protocol","run_contact_field_protocol")
        else:
            from matrix_kinetics.qualified_capture import run_qualified_capture as execute
            route="bane.qualified_capture";expected=("matrix_kinetics.qualified_capture","run_qualified_capture")
        try:
            manifest=load_keymaker_protocol_library().resolve_action("prediction_assignment",route)
            if manifest.status!="approved"or(manifest.owner_api,manifest.action)!=expected:raise RuntimeError("capture owner protocol mismatch")
            result=execute(args.zaff_contact_field if field_mode else args.bane_qualified_capture)
        except (OSError,ValueError,RuntimeError,MemoryError)as error:
            print(f"Keymaker capture: {error}");return 1
        print(json.dumps(result,indent=2))
        return 0 if not field_mode or result.get("mode")!="qualify"or result["accepted"]else 1
    if args.zaff_positive_transverse:
        from matrix_core import load_keymaker_protocol_library
        from matrix_architect.positive_transverse_protocol import run_positive_transverse_protocol
        try:
            manifest=load_keymaker_protocol_library().resolve_action("prediction_assignment","architect.positive_transverse_response")
            if manifest.status!="approved" or (manifest.owner_api,manifest.action)!=("matrix_architect.positive_transverse_protocol","run_positive_transverse_protocol"):
                raise RuntimeError("positive transverse owner protocol mismatch")
            result=run_positive_transverse_protocol(args.zaff_positive_transverse)
        except (OSError,ValueError,RuntimeError,MemoryError) as error:
            print(f"Keymaker positive transverse response: {error}");return 1
        print(json.dumps(result,indent=2))
        return 0 if result["kernel_fit_qualified"] else 1
    if args.qualify_xh_spectrum:
        from matrix_trinity.local_xh_protocol import run_local_normal_vcd_qualification
        try:
            result = run_local_normal_vcd_qualification(args.qualify_xh_spectrum)
        except (ValueError, OSError, KeyError) as exc:
            print(f"KeyMaker: final XH spectrum rejected: {exc}")
            return 2
        print(json.dumps(result, indent=2))
        return 0
    if args.xh_radial_profiles:
        from matrix_architect.radial_profiles import run_radial_profile_protocol
        try:
            result = run_radial_profile_protocol(args.xh_radial_profiles)
        except (ValueError, OSError, KeyError) as exc:
            print(f"KeyMaker: XH radial construction failed: {exc}")
            return 2
        print(json.dumps({"status": result["status"], "profiles": list(result["profiles"]),
                          "radial_fit_points": 0}, indent=2))
        return 0
    if args.zaff_incremental_fit:
        from matrix_architect.incremental_internal import run_incremental_internal_protocol
        try:
            result = run_incremental_internal_protocol(args.zaff_incremental_fit)
        except (ValueError, OSError, KeyError) as exc:
            print(f"KeyMaker: incremental internal fit failed: {exc}")
            return 2
        print(json.dumps({"status": result["status"], "stages": result["stages"],
                          "validation": result["validation"]}, indent=2))
        return 0

    if args.zaff4_internal_fit:
        from matrix_core import load_keymaker_protocol_library
        from matrix_architect.native_local_completion import run_internal_quartic_protocol
        try:
            manifest=load_keymaker_protocol_library().resolve_action("prediction_assignment","architect.native_zaff4_internal")
            if manifest.status!="approved" or (manifest.owner_api,manifest.action)!=("matrix_architect.native_local_completion","run_internal_quartic_protocol"):
                raise RuntimeError("internal ZAFF4 owner protocol mismatch")
            result=run_internal_quartic_protocol(args.zaff4_internal_fit)
        except (OSError,ValueError,RuntimeError,MemoryError) as error:
            print(f"Keymaker internal ZAFF4: {error}");return 1
        print(json.dumps(result,indent=2))
        return 0 if result["accepted"] else 1
    if args.zaff4_native_fit:
        from matrix_core import load_keymaker_protocol_library
        from matrix_architect.zaff4 import run_zaff4_native_protocol
        try:
            manifest=load_keymaker_protocol_library().resolve_action("prediction_assignment","architect.native_zaff4")
            if manifest.status!="approved" or (manifest.owner_api,manifest.action)!=("matrix_architect.zaff4","run_zaff4_native_protocol"):
                raise RuntimeError("ZAFF4 owner protocol mismatch")
            result=run_zaff4_native_protocol(args.zaff4_native_fit)
        except (OSError,ValueError,RuntimeError,MemoryError) as error:
            print(f"Keymaker ZAFF4: {error}");return 1
        print(json.dumps(result,indent=2))
        return 0 if result["local_derivatives_passed"] else 1
    if args.radiative_cascade:
        from matrix_core import load_keymaker_protocol_library
        from matrix_trinity.cascade_workflow import run_cascade_workflow
        try:
            protocol=load_keymaker_protocol_library().resolve_action("prediction_assignment","trinity.radiative_cascade")
            if protocol.status!="approved" or (protocol.owner_api,protocol.action)!=("matrix_trinity.cascade_workflow","run_cascade_workflow"):
                raise RuntimeError("radiative cascade owner changed")
            result=run_cascade_workflow(args.radiative_cascade)
        except (OSError,ValueError,RuntimeError,MemoryError,AssertionError) as error:
            print(f"Keymaker cascade: {error}");return 1
        print(json.dumps(result,indent=2));return 0 if result["complete"] else 2
    if args.native_pes_variational:
        from matrix_core import load_keymaker_protocol_library
        from matrix_trinity.native_pes_variational import run_native_pes_variational_protocol
        try:
            manifest=load_keymaker_protocol_library().resolve_action(
                "prediction_assignment", "trinity.native_pes_variational")
            if manifest.status!="approved" or (manifest.owner_api,manifest.action)!=(
                    "matrix_trinity.native_pes_variational","run_native_pes_variational_protocol"):
                raise RuntimeError("native PES protocol is not approved or its owner changed")
            result=run_native_pes_variational_protocol(args.native_pes_variational)
        except (OSError,ValueError,RuntimeError,MemoryError) as error:
            print(f"Keymaker: native-PES calculation failed: {error}")
            return 1
        print(json.dumps(result,indent=2,sort_keys=True))
        return 0 if result["local_state_numerical_controls_passed"] else 1
    if args.assemble_composite_rotational_input:
        from matrix_core import resolve_keymaker_protocol, sha256_file
        from matrix_rovib.composite_rotational import (
            PROTOCOL_ID,
            assemble_composite_rotational_input,
        )
        from matrix_rovib.contracts import DeltaBVibAlphaRow

        path = args.assemble_composite_rotational_input
        try:
            manifest = resolve_keymaker_protocol(PROTOCOL_ID)
            if manifest.status != "approved" or (manifest.owner_api, manifest.action) != (
                "matrix_rovib.composite_rotational", "assemble_composite_rotational_input"
            ):
                raise RuntimeError("composite rotational protocol owner mismatch")
            payload = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(payload, dict):
                raise ValueError("the composite rotational request must be an object")
            if payload.pop("schema", None) != "matrix.lock.composite_rotation_request.v1":
                raise ValueError("expected a composite rotational request with schema v1")
            payload["alpha_rows"] = tuple(DeltaBVibAlphaRow(**row) for row in payload["alpha_rows"])
            result = assemble_composite_rotational_input(**payload)
        except (OSError, KeyError, TypeError, ValueError, RuntimeError) as error:
            print(f"Keymaker: composite rotational input rejected: {error}")
            return 2
        print(json.dumps({
            "schema": "matrix.lock.composite_rotation_input.v1",
            "protocol_id": result.protocol_id,
            "protocol_sha256": manifest.sha256,
            "request_sha256": sha256_file(path),
            "equilibrium_MHz": result.equilibrium_MHz.tolist(),
            "passive_delta_vib_MHz": result.passive_delta_vib_MHz.tolist(),
            "reference_tensor_MHz": result.reference_tensor_MHz.tolist(),
            "explicit_modes": list(result.explicit_modes),
        }, indent=2))
        return 0
    if args.list_protocols or args.explain_protocol:
        from matrix_core import (
            load_architect_zaff_reference_protocol,
            load_keymaker_protocol_library,
        )

        library = load_keymaker_protocol_library()
        if args.explain_protocol:
            from matrix_core.architect_zaff_reference import ARCHITECT_ZAFF_REFERENCE_VERSIONS
            if args.explain_protocol in ARCHITECT_ZAFF_REFERENCE_VERSIONS:
                reference = load_architect_zaff_reference_protocol(args.explain_protocol)
                print(json.dumps(
                    {**reference, "sha256": ARCHITECT_ZAFF_REFERENCE_VERSIONS[
                        args.explain_protocol
                    ][1]},
                    indent=2, sort_keys=True,
                ))
                return 0
            try:
                manifest = library.resolve(args.explain_protocol)
            except KeyError as exc:
                print(f"Keymaker: {exc}")
                return 2
            payload = {
                "protocol_id": manifest.protocol_id,
                "manifest_version": manifest.manifest_version,
                "status": manifest.status,
                "owner_operation": manifest.owner_operation,
                "owner_api": manifest.owner_api,
                "action": manifest.action,
                "calculation_protocol": manifest.calculation_protocol,
                "backend_policy": manifest.backend_policy,
                "coordinate_policy": manifest.coordinate_policy,
                "dependencies": [
                    item.protocol_id
                    for item in library.dependency_order(manifest.protocol_id)[:-1]
                ],
                "gates": list(manifest.gates),
                "sha256": manifest.sha256,
                "library_sha256": library.sha256,
            }
            print(json.dumps(payload, indent=2, sort_keys=True))
            return 0
        records = [
            {
                "protocol_id": item.protocol_id,
                "version": item.manifest_version,
                "status": item.status,
                "owner": item.owner_operation,
                "sha256": item.sha256,
            }
            for item in library.list_protocols()
        ]
        from matrix_core.architect_zaff_reference import ARCHITECT_ZAFF_REFERENCE_VERSIONS
        for protocol_id, (_filename, digest) in ARCHITECT_ZAFF_REFERENCE_VERSIONS.items():
            reference = load_architect_zaff_reference_protocol(protocol_id)
            records.append({
                "protocol_id": protocol_id,
                "version": protocol_id.rsplit(".v", 1)[1] + ".0.0",
                "status": reference["status"],
                "owner": reference["owner_operation"],
                "sha256": digest,
            })
        if args.json:
            print(json.dumps({"library_sha256": library.sha256, "protocols": records}, indent=2, sort_keys=True))
        else:
            for record in records:
                print(
                    f"{record['protocol_id']}  {record['status']}  "
                    f"owner={record['owner']}  sha256={record['sha256']}"
                )
        return 0
    if args.fast_xtb_evaluate or args.sf_tda_evaluate or args.sf_tda_optimize:
        if sum((args.fast_xtb_evaluate, args.sf_tda_evaluate, args.sf_tda_optimize)) != 1:
            print("Keymaker: select one resident evaluation")
            return 2
        if args.resident_input is None or args.resident_output is None:
            print("Keymaker: resident evaluation requires --resident-input and --resident-output")
            return 2
        from matrix_chem import read_geometry
        from matrix_core import load_keymaker_protocol_library, sha256_file
        from matrix_gfn2.keymaker_handoff import evaluate_fast_xtb, evaluate_sf_tda
        from .atomic_io import atomic_json_write

        sf_tda = bool(args.sf_tda_evaluate)
        identifier = (
            "link-sf-tda-optimization.v1" if args.sf_tda_optimize
            else "gfn2-sf-tda-evaluation.v1" if sf_tda
            else "gfn2-fast-xtb-evaluation.v1"
        )
        try:
            source = args.resident_input.expanduser().resolve(strict=True)
            library = load_keymaker_protocol_library()
            protocol = library.resolve(identifier)
            if protocol.status != "approved":
                raise RuntimeError(f"protocol is not approved: {identifier}")
            expected_implementation = (
                ("matrix_link.sf_tda_workflow", "optimize_sf_tda")
                if args.sf_tda_optimize else
                ("matrix_gfn2.keymaker_handoff", "evaluate_sf_tda" if sf_tda else "evaluate_fast_xtb")
            )
            if (protocol.owner_api, protocol.action) != expected_implementation:
                raise RuntimeError(f"resident protocol implementation changed: {identifier}")
            input_sha256 = sha256_file(source)
            if args.sf_tda_optimize:
                from matrix_gfn2 import load_sf_tda_contract
                from matrix_link import OptimizerSettings, coordinate_model_from_xyzin, optimizer_result_to_json
                from matrix_link.sf_tda_workflow import SFTDAOptimizationProtocol, optimize_sf_tda
                from matrix_smith import read_gic_definition_from_xyzin

                read_gic_definition_from_xyzin(source)
                coordinate_model = coordinate_model_from_xyzin(source, kind="sonic")
                frozen = SFTDAOptimizationProtocol(
                    args.sf_tda_target_state,
                    initial_roots=max(args.sf_tda_roots, args.sf_tda_target_state),
                )
                output = args.resident_output.expanduser().resolve()
                run_dir = output.parent / f"{output.stem}.sf-tda-link-run"
                optimized = optimize_sf_tda(
                    source, run_dir=run_dir, coordinate_model=coordinate_model,
                    target_state_id=args.sf_tda_target_state,
                    charge=args.resident_charge,
                    multiplicity=2 if args.resident_multiplicity is None else args.resident_multiplicity,
                    protocol=frozen,
                    settings=OptimizerSettings(max_steps=args.sf_tda_max_steps, stationary_point="minimum"),
                )
                result = {
                    "schema": "matrix.keymaker.sf_tda_optimization_result.v1",
                    "scientific_contract_sha256": load_sf_tda_contract().sha256,
                    "optimization": optimizer_result_to_json(optimized),
                }
            else:
                geometry = read_geometry(source)
                evaluator = evaluate_sf_tda if sf_tda else evaluate_fast_xtb
                options = {
                    "charge": args.resident_charge,
                    "multiplicity": (
                        (2 if sf_tda else 1)
                        if args.resident_multiplicity is None
                        else args.resident_multiplicity
                    ),
                }
                if sf_tda:
                    options["roots"] = args.sf_tda_roots
                result = evaluator(geometry.atoms, geometry.coordinates_angstrom, **options)
            if sha256_file(source) != input_sha256:
                raise RuntimeError("resident evaluator modified the immutable input")
            result["keymaker_protocol"] = {
                "protocol_id": protocol.protocol_id,
                "manifest_version": protocol.manifest_version,
                "sha256": protocol.sha256,
                "library_sha256": library.sha256,
            }
            result["input"] = {"path": str(source), "sha256": input_sha256}
            output = args.resident_output.expanduser().resolve()
            atomic_json_write(output, result)
        except (OSError, RuntimeError, ValueError) as exc:
            print(f"Keymaker: resident evaluation failed: {exc}")
            return 1
        print(json.dumps(result, indent=2, sort_keys=True) if args.json else f"Keymaker result: {output}")
        return 0
    if args.fit_b3lyp_mp2_hessian_corpus:
        required = {
            "--xtb-corpus-campaign": args.xtb_corpus_campaign,
            "--b3lyp-corpus-campaign": args.b3lyp_corpus_campaign,
            "--xtb-corpus-artifacts": args.xtb_corpus_artifacts,
            "--b3lyp-mp2-output": args.b3lyp_mp2_output,
        }
        missing = [name for name, value in required.items() if value is None]
        if missing:
            print("Keymaker: --fit-b3lyp-mp2-hessian-corpus requires " + ", ".join(missing))
            return 2
        from .owner_engines.zaff_fit import execute_b3lyp_mp2_hessian_corpus
        try:
            result = execute_b3lyp_mp2_hessian_corpus(
                mp2_campaign=args.xtb_corpus_campaign,
                b3lyp_campaign=args.b3lyp_corpus_campaign,
                artifacts=args.xtb_corpus_artifacts,
                output=args.b3lyp_mp2_output,
            )
        except (OSError, RuntimeError, ValueError) as exc:
            print(f"Keymaker: B3LYP-to-MP2 Hessian fit failed: {exc}")
            return 1
        print(json.dumps(result, indent=2, sort_keys=True) if args.json else (
            f"Keymaker B3LYP-to-MP2 Hessian fit: {result['status']}\n"
            f"Selected factors: {result['selection']['factor_count']}\n"
            f"Validation RMS: {result['metrics']['validation']['frequency_rms_error_cm-1']:.3f} cm-1\n"
            f"Output: {args.b3lyp_mp2_output}"
        ))
        return 0
    if args.fit_xtb_hessian_scales:
        required = {
            "--xtb-reference-hessian": args.xtb_reference_hessian,
            "--xtb-cartesian-hessian": args.xtb_cartesian_hessian,
            "--xtb-primitive-manifest": args.xtb_primitive_manifest,
            "--xtb-oracle-topology": args.xtb_oracle_topology,
            "--xtb-observables": args.xtb_observables,
            "--xtb-scale-output": args.xtb_scale_output,
        }
        missing = [name for name, value in required.items() if value is None]
        if missing:
            print("Keymaker: --fit-xtb-hessian-scales requires " + ", ".join(missing))
            return 2
        from .owner_engines.zaff_fit import execute_xtb_hessian_scaling
        try:
            result = execute_xtb_hessian_scaling(
                reference_hessian=args.xtb_reference_hessian,
                xtb_hessian=args.xtb_cartesian_hessian,
                primitive_manifest=args.xtb_primitive_manifest,
                oracle_topology=args.xtb_oracle_topology,
                xtb_observables=args.xtb_observables,
                output=args.xtb_scale_output,
                engine="gdv",
            )
        except (OSError, RuntimeError, ValueError) as exc:
            print(f"Keymaker: xTB Hessian scaling failed: {exc}")
            return 1
        selected = result["selected_model"]
        metrics = result["selected_metrics"]
        print(json.dumps(result, indent=2, sort_keys=True) if args.json else (
            f"Keymaker xTB Hessian scaling: {result['status']}\n"
            f"Selected factors: {selected['factor_count']} ({selected['partition']})\n"
            f"RMS/overlap: {metrics['frequency_rms_error_cm-1']:.3f}/"
            f"{metrics['mean_assigned_mode_overlap']:.3f}\n"
            f"Output: {args.xtb_scale_output}"
        ))
        return 0
    if args.fit_xtb_hessian_corpus:
        required = {
            "--xtb-corpus-campaign": args.xtb_corpus_campaign,
            "--xtb-corpus-artifacts": args.xtb_corpus_artifacts,
            "--xtb-corpus-output": args.xtb_corpus_output,
        }
        missing = [name for name, value in required.items() if value is None]
        if missing:
            print("Keymaker: --fit-xtb-hessian-corpus requires " + ", ".join(missing))
            return 2
        from .owner_engines.zaff_fit import execute_xtb_hessian_corpus
        try:
            result = execute_xtb_hessian_corpus(
                campaign=args.xtb_corpus_campaign,
                artifacts=args.xtb_corpus_artifacts,
                output=args.xtb_corpus_output,
            )
        except (OSError, RuntimeError, ValueError) as exc:
            print(f"Keymaker: LINK-XTB Hessian corpus fit failed: {exc}")
            return 1
        selected = result["selection"]
        print(json.dumps(result, indent=2, sort_keys=True) if args.json else (
            f"Keymaker LINK-XTB corpus fit: {result['status']}\n"
            f"Selected factors: {selected['factor_count']}\n"
            f"Validation plateau: {selected['plateau_detected']}\n"
            f"Output: {args.xtb_corpus_output}"
        ))
        return 0
    if args.fit_zaff_sparse_couplings:
        required = {
            "--zaff-hessian": args.zaff_hessian,
            "--zaff-primitive-manifest": args.zaff_primitive_manifest,
            "--zaff-cm5": args.zaff_cm5,
            "--zaff-seed": args.zaff_seed,
            "--zaff-diagonal-fit": args.zaff_diagonal_fit,
            "--zaff-sparse-output": args.zaff_sparse_output,
        }
        missing = [name for name, value in required.items() if value is None]
        if missing:
            print("Keymaker: --fit-zaff-sparse-couplings requires " + ", ".join(missing))
            return 2
        from .owner_engines.zaff_fit import execute_sparse_coupling_fit
        try:
            result = execute_sparse_coupling_fit(
                hessian=args.zaff_hessian, primitive_manifest=args.zaff_primitive_manifest,
                cm5=args.zaff_cm5, zaff_seed=args.zaff_seed,
                diagonal_fit=args.zaff_diagonal_fit, output=args.zaff_sparse_output,
                engine="gdv",
            )
        except (OSError, RuntimeError, ValueError) as exc:
            print(f"Keymaker: sparse ZAFF fit failed: {exc}")
            return 1
        final = result["final_metrics"]
        print(json.dumps(result, indent=2, sort_keys=True) if args.json else (
            f"Keymaker sparse ZAFF fit: {result['status']}\n"
            f"Couplings: {final['coupling_count']}\n"
            f"RMS/overlap: {final['frequency_rms_error_cm-1']:.3f}/"
            f"{final['mean_assigned_mode_overlap']:.3f}\n"
            f"Output: {args.zaff_sparse_output}"
        ))
        return 0
    if args.optimize_gfn2_zaff:
        required = {
            "--zaff-smith-xyzin": args.zaff_smith_xyzin,
            "--zaff-field": args.zaff_field,
            "--gfn2-zaff-run-dir": args.gfn2_zaff_run_dir,
        }
        missing = [name for name, value in required.items() if value is None]
        if missing:
            print("Keymaker: --optimize-gfn2-zaff requires " + ", ".join(missing))
            return 2
        from matrix_core import load_keymaker_protocol_library, sha256_file
        from matrix_link import OptimizerSettings, coordinate_model_from_xyzin, optimize_geometry, optimizer_result_to_json
        from matrix_link.scan import QMScanBackend

        protocol = load_keymaker_protocol_library().resolve_action(
            "exploitation", "link.optimize_gfn2_zaff",
            options={"backend": "gfn2_zaff_composite_two_morse_energy_xh"},
        )
        run_dir = args.gfn2_zaff_run_dir.expanduser().resolve()
        try:
            geometry_path = args.zaff_smith_xyzin.expanduser().resolve(strict=True)
            field_path = args.zaff_field.expanduser().resolve(strict=True)
            geometry_sha256 = sha256_file(geometry_path)
            field_sha256 = sha256_file(field_path)
            result = optimize_geometry(
                geometry_path, run_dir=run_dir,
                coordinate_model=coordinate_model_from_xyzin(geometry_path, kind="sonic"),
                backend=QMScanBackend(
                    name="gfn2_zaff_composite_two_morse_energy_xh", force_field=field_path,
                    charge=args.resident_charge,
                    multiplicity=args.resident_multiplicity or 1,
                    properties=("energy", "gradient"),
                ),
                settings=OptimizerSettings(max_steps=args.gfn2_zaff_max_steps, stationary_point="minimum"),
            )
            if sha256_file(geometry_path) != geometry_sha256 or sha256_file(field_path) != field_sha256:
                raise RuntimeError("GFN2+Delta(ZAFF) input changed during optimization")
            record = {
                "schema": "matrix.qm.result.v1",
                "protocol": {"id": protocol.protocol_id, "sha256": protocol.sha256},
                "method": "GFN2-XTB+Delta(ZAFF)",
                "inputs": {
                    "geometry": {"path": str(geometry_path), "sha256": geometry_sha256},
                    "force_field": {"path": str(field_path), "sha256": field_sha256},
                },
                "optimizer": optimizer_result_to_json(result),
            }
            output = run_dir / "gfn2-zaff-composite-result.json"
            output.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        except (OSError, RuntimeError, ValueError) as exc:
            print(f"Keymaker: GFN2+Delta(ZAFF) optimization failed: {exc}")
            return 1
        print(json.dumps(record, indent=2, sort_keys=True) if args.json else (
            f"Keymaker GFN2+Delta(ZAFF): {'CONVERGED' if result.converged else 'NOT CONVERGED'}\n"
            f"Result: {output}"
        ))
        return 0 if result.converged else 1
    if args.run_hdcpt2_gfn2_zaff:
        if args.zaff_field is None or args.hdcpt2_run_dir is None:
            print("Keymaker: --run-hdcpt2-gfn2-zaff requires --zaff-field and --hdcpt2-run-dir")
            return 2
        from matrix_vpt2_vci import run_gfn2_zaff_hdcpt2
        try:
            result = run_gfn2_zaff_hdcpt2(
                args.zaff_field, args.hdcpt2_run_dir,
                harmonic_modes=tuple(mode - 1 for mode in args.hdcpt2_harmonic_mode),
                temperature_kelvin=args.hdcpt2_temperature_kelvin,
                workers=args.hdcpt2_workers,
            )
        except (OSError, RuntimeError, ValueError) as exc:
            print(f"Keymaker: GFN2-XTB+Delta(ZAFF) HDCPT2 failed: {exc}")
            return 1
        print(json.dumps(result, indent=2, sort_keys=True) if args.json else (
            f"Keymaker HDCPT2: {len(result['fundamentals_cm-1'])} fundamentals; "
            f"result {args.hdcpt2_run_dir / 'gfn2_zaff_hdcpt2_result.json'}"
        ))
        return 0
    if args.refit_gfn2_morse_cubics:
        required = {
            "--zaff-field": args.zaff_field,
            "--zaff-computed-cubic-job": args.zaff_computed_cubic_job,
            "--zaff-b3lyp-anharmonic-log": args.zaff_b3lyp_anharmonic_log,
            "--zaff-fit-output": args.zaff_fit_output,
            "--zaff-cubic-refit-report": args.zaff_cubic_refit_report,
        }
        missing = [name for name, value in required.items() if value is None]
        if missing:
            print("Keymaker: --refit-gfn2-morse-cubics requires " + ", ".join(missing))
            return 2
        from .owner_engines.zaff_fit import execute_gfn2_morse_cubic_refit
        try:
            result = execute_gfn2_morse_cubic_refit(
                base_field=args.zaff_field,
                computed_cubic_job=args.zaff_computed_cubic_job,
                b3lyp_anharmonic_log=args.zaff_b3lyp_anharmonic_log,
                output_field=args.zaff_fit_output,
                output_report=args.zaff_cubic_refit_report,
            )
        except (OSError, RuntimeError, ValueError) as exc:
            print(f"Keymaker: Morse cubic refit failed: {exc}")
            return 1
        print(json.dumps(result, indent=2, sort_keys=True) if args.json else (
            f"Keymaker Morse cubic refit: {result['semidiagonal_cubic_rmse_before']:.6g}"
            f" -> {result['semidiagonal_cubic_rmse_after']:.6g}"
        ))
        return 0
    if args.fit_gfn2_residual_zaff:
        required = {
            "--zaff-smith-xyzin": args.zaff_smith_xyzin,
            "--zaff-hessian": args.zaff_hessian,
            "--zaff-fit-output": args.zaff_fit_output,
        }
        missing = [name for name, value in required.items() if value is None]
        if missing:
            print("Keymaker: --fit-gfn2-residual-zaff requires " + ", ".join(missing))
            return 2
        from .owner_engines.zaff_fit import execute_gfn2_residual_fit
        try:
            result = execute_gfn2_residual_fit(
                geometry=args.zaff_smith_xyzin, hessian=args.zaff_hessian,
                output=args.zaff_fit_output, engine=args.zaff_engine,
                charge=args.resident_charge,
                multiplicity=args.resident_multiplicity or 1,
                soft_mode_target_frequency_cm1=args.zaff_soft_mode_target_frequency_cm1,
            )
        except (OSError, RuntimeError, ValueError) as exc:
            print(f"Keymaker: GFN2 residual ZAFF fit failed: {exc}")
            return 1
        print(json.dumps(result, indent=2, sort_keys=True) if args.json else (
            f"Keymaker GFN2 residual ZAFF fit: {result['status']}\n"
            f"Gradient/Hessian errors: {result['gradient_max_error_hartree_per_bohr']:.3e}/"
            f"{result['hessian_relative_frobenius_error']:.3e}\n"
            f"Field: {result['fitted_field']}"
        ))
        return 0 if result["accepted"] else 1
    if args.fit_validate_zaff:
        required = {
            "--zaff-hessian": args.zaff_hessian,
            "--zaff-primitive-manifest": args.zaff_primitive_manifest,
            "--zaff-cm5": args.zaff_cm5,
            "--zaff-seed": args.zaff_seed,
            "--zaff-fit-output": args.zaff_fit_output,
        }
        missing = [name for name, value in required.items() if value is None]
        if missing:
            print("Keymaker: --fit-validate-zaff requires " + ", ".join(missing))
            return 2
        if args.zaff_stationarity_geometry is not None or args.zaff_pareto_weights is not None:
            print("Keymaker: stationarity and Pareto options belong to the archived diagonal fit; the geminal fit uses the frozen Hessian and all modes.")
            return 2
        from .owner_engines.zaff_fit import execute_geminal_coupled_harmonic_fit
        try:
            common = dict(
                hessian=args.zaff_hessian, primitive_manifest=args.zaff_primitive_manifest,
                cm5=args.zaff_cm5, zaff_seed=args.zaff_seed,
                output=args.zaff_fit_output, engine=args.zaff_engine,
            )
            result = execute_geminal_coupled_harmonic_fit(**common)
        except (OSError, RuntimeError, ValueError) as exc:
            print(f"Keymaker: ZAFF fit failed: {exc}")
            return 1
        print(json.dumps(result, indent=2, sort_keys=True) if args.json else (
            f"Keymaker ZAFF geminal-coupled fit: {result['status']}\n"
            f"RMS/overlap: {result['frequency_rms_error_cm-1']:.3f}/"
            f"{result['mean_assigned_mode_overlap']:.3f}\n"
            f"Fit: {args.zaff_fit_output}\nField: {result['fitted_field']}"
        ))
        return 0 if result["accepted"] else 1
    if args.radical_fragmentation:
        if args.fragmentation_source is None:
            print("Keymaker: --radical-fragmentation requires --fragmentation-source.")
            return 2
        matrix_root = _find_matrix_root()
        reaction_src = matrix_root / "subrepos" / "matrix-reaction-network" / "src"
        if not reaction_src.is_dir():
            print(f"Keymaker: reaction-network source not found: {reaction_src}")
            return 2
        sys.path.insert(0, str(reaction_src))
        from matrix_reaction_network.workflow import FragmentationWorkflow, WorkflowConfig

        result = FragmentationWorkflow(
            WorkflowConfig(
                source=args.fragmentation_source,
                output_directory=args.fragmentation_output,
                oracle_report=args.fragmentation_oracle_report,
                bde_csv=args.fragmentation_bde_csv,
                max_candidates=args.fragmentation_max_candidates,
                lcb26_root=matrix_root / "data" / "lcb26",
            )
        ).run()
        if args.json:
            print(json.dumps(result.to_dict(), indent=2, sort_keys=True))
        else:
            print(f"Keymaker fragmentation: {result.status}")
            print(f"Fragment/isomer proposals: {len(result.proposals)}")
            print("Thermochemical scheme:")
            for item in result.thermochemical_scheme:
                delta = item.get("delta_h_kcal_mol")
                print(f"  {item['reaction']}   ΔH = {delta if delta is not None else 'BDE_MISSING'} kcal/mol")
            print(f"Run: {result.run_directory}")
        return 0 if result.status in {"PROPOSALS_READY", "NO_CANDIDATES"} else 1
    if args.host_snapshot_json:
        from matrix_core import build_host_capability_snapshot, host_snapshot_json
        from .capabilities import load_runtime_capabilities

        environment = load_runtime_capabilities(args.project_root).environment
        print(host_snapshot_json(build_host_capability_snapshot(environment)))
        return 0
    if args.doctor:
        return _runtime_doctor(as_json=args.json)
    if args.release_candidate:
        from .keymaker_release_candidate import build_release_candidate_report

        report = build_release_candidate_report(_find_matrix_root())
        print(
            json.dumps(report, indent=2, sort_keys=True)
            if args.json
            else f"Keymaker release candidate: {report['status']}\n" + "\n".join(report["issues"])
        )
        return 0 if report["status"] == "PASS" else 1
    if args.release_gate_output is not None:
        if not args.release_gate_tag:
            print("Keymaker: --release-gate-output requires --release-gate-tag.")
            return 2
        root = _find_matrix_root()
        command = [
            sys.executable,
            str(root / "tools/release/run_consolidated_release_gate.py"),
            str(args.release_gate_output),
            "--tag",
            args.release_gate_tag,
        ]
        if args.release_gate_allowed_signers is not None:
            command.extend(("--allowed-signers", str(args.release_gate_allowed_signers)))
        if args.release_gate_skip_tests:
            command.append("--skip-tests")
        if args.release_gate_dry_run:
            command.append("--dry-run")
        result = subprocess.run(command, cwd=root, check=False)
        if result.returncode == 0 and not args.release_gate_dry_run:
            registry_command = [
                sys.executable,
                str(root / "tools/release/update_release_registry.py"),
                str(args.release_gate_output / "release-gate-report.json"),
                "--registry",
                str(args.release_registry),
            ]
            return subprocess.run(registry_command, cwd=root, check=False).returncode
        return result.returncode
    if args.activate_release:
        root = _find_matrix_root()
        command = [
            sys.executable,
            str(root / "tools/release/activate_qualified_release.py"),
            args.activate_release,
            "--registry",
            str(args.release_registry),
        ]
        if args.activate_release_dry_run:
            command.append("--dry-run")
        return subprocess.run(command, cwd=root, check=False).returncode
    if args.audit_config:
        from .keymaker_config_audit import audit_obsolete_configuration

        report = audit_obsolete_configuration()
        print(
            json.dumps(report, indent=2, sort_keys=True)
            if args.json
            else f"Keymaker configuration audit: {report['status']}\n"
            + "\n".join(str(item) for item in report["findings"])
        )
        return 0 if report["status"] == "PASS" else 1
    if args.preflight_runtime or args.require_runtime_doctor:
        runtime_status = _runtime_doctor(as_json=False)
        if runtime_status and args.require_runtime_doctor:
            return runtime_status
    if args.maintenance:
        from matrix_core.entrypoints import matrix_command

        root = _find_matrix_root()
        command = ["maintenance"]
        if args.maintenance_output is not None:
            command.extend(("--output", str(args.maintenance_output)))
        if args.maintenance_skip_nodes:
            command.append("--skip-nodes")
        return subprocess.run((*matrix_command(), *command), cwd=root, check=False).returncode
    if args.refresh_hosts:
        if args.project_root is None:
            print("Keymaker: --refresh-hosts requires --project-root.")
            return 2
        from .owner_engines.keymaker_pipeline import KeymakerPipeline

        snapshot = KeymakerPipeline(args.project_root).refresh_remote_nodes()
        print(json.dumps(snapshot["operations"]["remote_nodes"], indent=2, sort_keys=True))
        return 0
    if args.list_workflows:
        from .keymaker import end_to_end_workflow_catalog

        for key, title, description in end_to_end_workflow_catalog():
            print(f"{key}\t{title}\t{description}")
        return 0
    if args.list_calculation_protocols:
        from matrix_core import load_calculation_protocol_atlas

        atlas = load_calculation_protocol_atlas()
        print("protocol\towner\tstationary-point\tcategory")
        for protocol in atlas.protocols:
            print(
                f"{protocol.protocol_id}\t{protocol.owner_operation}\t"
                f"{protocol.stationary_point}\t{protocol.category}"
            )
        return 0
    if args.list_packages:
        from matrix_core import package_registry_lines

        print("package\tmode\tlayer\tcapabilities\texecutors")
        print("\n".join(package_registry_lines()))
        return 0
    if args.package_registry_json:
        from matrix_core import package_registry_json

        print(package_registry_json())
        return 0
    if args.suggest_request:
        from .keymaker import suggested_workflow_request

        try:
            print(suggested_workflow_request(args.suggest_request))
        except ValueError as exc:
            print(f"Keymaker: {exc}")
            return 2
        return 0
    if args.lcb26_query:
        from matrix_link import query_lcb26, render_lcb26_query_png

        if args.lcb26_root is None:
            print("Keymaker: --lcb26-root is required for LCB26 query.")
            return 2
        elements, counts = [], {}
        for value in args.lcb26_element:
            if "=" in value:
                symbol, count = value.split("=", 1)
                counts[symbol] = int(count)
            else:
                elements.append(value)
        rows = query_lcb26(
            args.lcb26_root,
            name=args.lcb26_name,
            smiles=args.lcb26_smiles,
            formula=args.lcb26_formula,
            dataset=args.lcb26_dataset,
            elements=elements,
            element_counts=counts,
            ring_count=args.lcb26_ring_count,
            atom_count=args.lcb26_atom_count,
        )
        print(json.dumps(list(rows), indent=2, sort_keys=True))
        if args.lcb26_image is not None:
            print(render_lcb26_query_png(rows, args.lcb26_image))
        return 0
    if args.refine_structure:
        from .refine_structure_workflow import run_complete_refine_structure

        source = args.refine_smiles or (
            str(args.refine_xyz) if args.refine_xyz is not None else args.refine_source
        )
        if not source or args.refine_lcb26_root is None:
            print("Keymaker: --refine-lcb26-root e una sorgente SMILES/XYZ sono obbligatori.")
            return 2
        output = args.refine_output or Path.cwd() / "keymaker-refine-structure" / "refined.xyz"
        result = run_complete_refine_structure(
            source,
            output,
            lcb26_root=args.refine_lcb26_root,
            declared_level=args.refine_level,
            source_kind="smiles" if args.refine_smiles else ("xyz" if args.refine_xyz else "auto"),
            fragment_limit=args.refine_fragment_limit,
            charge=args.charge,
            multiplicity=args.multiplicity,
            threads=args.refine_threads,
            population_strategy=args.refine_populations,
        )
        print(
            json.dumps(result.to_dict(), indent=2, sort_keys=True)
            if args.json
            else result.output_xyz
        )
        return 0
    if args.build_peptide:
        from .peptide_workflow import run_build_peptide

        if not args.peptide_sequence or args.peptide_lcb26_root is None:
            print("Keymaker: --peptide-sequence e --peptide-lcb26-root sono obbligatori.")
            return 2
        try:
            states = {
                int(position): state.strip()
                for position, state in (value.split("=", 1) for value in args.peptide_residue_state)
            }
        except (TypeError, ValueError):
            print("Keymaker: usare --peptide-residue-state POSITION=STATE.")
            return 2
        output = args.peptide_output or Path.cwd() / "keymaker-peptide" / "peptide.xyz"
        result = run_build_peptide(
            args.peptide_sequence,
            output,
            lcb26_root=args.peptide_lcb26_root,
            n_terminus=args.peptide_n_terminus,
            c_terminus=args.peptide_c_terminus,
            conformation=args.peptide_conformation,
            residue_states=states,
            multiplicity=args.multiplicity,
        )
        print(
            json.dumps(result.to_dict(), indent=2, sort_keys=True)
            if args.json
            else result.output_xyz
        )
        return 0
    if args.hybrid_fchk is not None:
        return _run_hybrid_anharmonic(args)
    if args.ring_target_cp is not None:
        return _run_ring_reconstruction(args)
    if args.ts_minima is not None:
        if args.project_root is None:
            print("Keymaker: --project-root is required with --ts-minima.")
            return 2
        if args.stationary_point != "transition-state":
            print("Keymaker: --ts-minima requires --stationary-point transition-state.")
            return 2
        from .ts_guess_workflow import run_transition_state_guess_from_minima

        try:
            mapping = (
                tuple(int(value) - 1 for value in args.ts_atom_mapping.replace(",", " ").split())
                if args.ts_atom_mapping.strip()
                else None
            )
            result = run_transition_state_guess_from_minima(
                args.project_root,
                args.ts_minima[0],
                args.ts_minima[1],
                images=args.ts_guess_images,
                output_directory=args.ts_guess_output,
                backend="xtb" if args.backend == "auto" else args.backend,
                method="GFN2-xTB" if args.method == "B3LYP" else args.method,
                atom_mapping=mapping,
            )
        except (OSError, RuntimeError, ValueError) as exc:
            print(f"Keymaker: two-minimum TS guess stopped: {exc}")
            return 1
        print(
            json.dumps(result.to_dict(), indent=2, sort_keys=True)
            if args.json
            else result.central_guess
        )
        return 0
    if args.structure is not None or args.smiles is not None or args.msr is not None:
        from matrix_core import read_workflow_plan

        if args.project_root is None:
            print("Keymaker: --project-root is required with --structure or --smiles.")
            return 2
        try:
            recipe = read_workflow_plan(args.project_root).recipe_key
        except (OSError, ValueError) as exc:
            print(f"Keymaker: cannot read the project workflow: {exc}")
            return 2
        if recipe == "structure_to_sonic":
            return _run_structure_to_sonic(args)
        if recipe == "geometry_optimization":
            return _run_geometry_optimization(args)
        if recipe == "msr_semiexperimental_refinement":
            if args.msr is None:
                print("Keymaker: this project needs --msr with the legacy MSR input file.")
                return 2
            return _run_msr_refinement(args)
        print(f"Keymaker: recipe {recipe!r} is not executable from a molecular source yet.")
        return 2
    if args.command:
        return _review_and_execute(args.command)
    if not sys.stdin.isatty():
        print(
            "Keymaker: matrix-cli needs an interactive choice. Provide a command after "
            "matrix-cli and set MATRIX_KEYMAKER_APPROVED=1 only for reviewed automation."
        )
        return 2
    print("Keymaker: What do you want to do?")
    print("  1. Create and guide a scientific project")
    print("  2. Review and execute a MATRIX CLI command")
    choice = input("You [1/2]: ").strip()
    if choice == "2":
        command = shlex.split(input("Keymaker: command after 'matrix': ").strip())
        if not command:
            print("Keymaker: no command was supplied; nothing was executed.")
            return 1
        return _review_and_execute(command)
    from .keymaker import KeymakerSession

    session = KeymakerSession(args.projects_dir)
    print(f"Keymaker: {session.opening_message}")
    print(f"Keymaker: {session.prompt}")
    while True:
        try:
            message = input("You: ")
        except (EOFError, KeyboardInterrupt):
            print("\nKeymaker: Session closed; no existing project was overwritten.")
            return 0
        reply = session.answer(message)
        print(f"Keymaker: {reply.text}")


def _run_structure_to_sonic(args: argparse.Namespace) -> int:
    from .structure_to_sonic import StructureToSonicWorkflow

    try:
        workflow = StructureToSonicWorkflow(args.project_root)
        try:
            if args.structure is not None:
                workflow.start_file(args.structure)
            else:
                workflow.start_smiles(args.smiles)
            state = workflow.wait(timeout=args.timeout)
        finally:
            workflow.close()
    except (OSError, RuntimeError, ValueError, TimeoutError) as exc:
        print(f"Keymaker: ORACLE → SMITH stopped: {exc}")
        return 1
    if args.json:
        print(json.dumps(asdict(state), indent=2, sort_keys=True))
    else:
        print(f"Keymaker: {state.message}")
        if state.phase == "ready_to_visualize":
            print(f"Native project: {state.xyzin}")
            print(f"Human SONIC report: {state.coordinate_report}")
            print(f"Motion trajectory: {state.aggregate_trajectory}")
    return 0 if state.phase == "ready_to_visualize" else 1


def _run_hybrid_anharmonic(args: argparse.Namespace) -> int:
    from .hybrid_anharmonic import HybridAnharmonicSettings, HybridAnharmonicWorkflow

    if args.project_root is None:
        print("Keymaker: --project-root is required with --hybrid-fchk.")
        return 2
    if not args.hybrid_path_pair:
        print("Keymaker: at least one --hybrid-path-pair is required.")
        return 2
    settings = HybridAnharmonicSettings(
        fchk=str(args.hybrid_fchk),
        path_pairs=tuple((str(lower), str(upper)) for lower, upper in args.hybrid_path_pair),
        anharmonic_log=str(args.hybrid_anharmonic_log or ""),
        dvr_levels=str(args.hybrid_dvr_levels or ""),
        checkpoint=args.hybrid_checkpoint,
        route=args.hybrid_route,
        processors=args.hybrid_processors,
        memory=args.hybrid_memory,
        minimum_principal_overlap=args.hybrid_minimum_principal_overlap,
        minimum_projection_gap=args.hybrid_minimum_projection_gap,
        maximum_active_projection=args.hybrid_maximum_active_projection,
        minimum_tangent_singular_value=args.hybrid_minimum_tangent_singular_value,
        maximum_mode_orthogonality_error=args.hybrid_maximum_mode_orthogonality_error,
    )
    try:
        workflow = HybridAnharmonicWorkflow(args.project_root)
        try:
            workflow.start(settings)
            state = workflow.wait(timeout=args.timeout)
        finally:
            workflow.close()
    except (OSError, RuntimeError, ValueError, TimeoutError) as exc:
        print(f"Keymaker: hybrid DVR/GVPT2 workflow stopped: {exc}")
        return 1
    if args.json:
        print(json.dumps(asdict(state), indent=2, sort_keys=True))
    else:
        print(f"Keymaker: {state.message}")
        print(f"Scientific report: {state.report}")
        if state.phase == "partitioned" and state.gaussian_input:
            print(f"Prepared transverse calculation: {state.gaussian_input}")
    return 0 if state.phase in {"partitioned", "completed"} else 1


def _run_geometry_optimization(args: argparse.Namespace) -> int:
    from matrix_qm import BasisSetConfirmationRequired
    from .owner_engines.geometry_optimization import GeometryOptimizationWorkflow, LinkOptimizationSettings

    try:
        workflow = GeometryOptimizationWorkflow(args.project_root)
        try:
            if args.resume:
                state = workflow.prepare_resume()
            elif workflow.awaiting_confirmation:
                state = workflow.state
            else:
                if args.structure is not None:
                    workflow.start_file(
                        args.structure,
                        stationary_point=args.stationary_point,
                    )
                else:
                    workflow.start_smiles(
                        args.smiles,
                        stationary_point=args.stationary_point,
                    )
                state = workflow.wait_for_idle(timeout=args.timeout)
            if state.phase != "awaiting_link_confirmation":
                raise RuntimeError(state.last_error or state.message)
            settings = LinkOptimizationSettings(
                stationary_point=args.stationary_point.replace("-", "_"),
                backend=args.backend,
                method=args.method,
                basis=args.basis,
                basis_file=str(args.basis_file or ""),
                route=args.route,
                extra_args=tuple(args.extra_arg),
                executable=args.executable,
                engine_command=args.engine_command,
                force_field=str(args.force_field or ""),
                zaff_library=str(args.zaff_library or ""),
                execution=args.execution,
                remote_host=args.remote_host,
                remote_root=args.remote_root,
                remote_poll_seconds=args.remote_poll_seconds,
                charge=args.charge,
                multiplicity=args.multiplicity,
                electronic_state=args.electronic_state,
                excited_states=args.excited_states,
                state_spin=args.state_spin,
                freeze_core=args.freeze_core,
                coordinate_kind=args.coordinate_kind,
                coordinates=tuple(args.coordinate),
                variables=str(args.variables or ""),
                max_steps=args.max_steps,
                fixed_atoms=tuple(args.fixed_atom),
                step_model=args.step_model.replace("-", "_"),
                lbfgs_history=args.lbfgs_history,
                lbfgs_min_active_coordinates=args.lbfgs_min_active_coordinates,
                lbfgs_dense_memory_limit_mb=args.lbfgs_dense_memory_limit_mb,
                optimizer_checkpoint_interval=args.optimizer_checkpoint_interval,
                chart_lifecycle=args.chart_lifecycle,
                convergence=args.convergence,
                resume=args.resume,
                core_valence_exponential=args.core_valence_exponential,
                gradient_mode=args.gradient_mode,
                numerical_gradient_step_bohr=args.numerical_gradient_step_bohr,
                numerical_gradient_stencil=args.numerical_gradient_stencil,
                backend_workers=args.backend_workers,
                fd_parallel_workers=args.fd_parallel_workers,
                backend_memory_gb=args.backend_memory_gb,
                backend_timeout=args.backend_timeout,
                canonical_qm_request=str(args.canonical_qm_request or ""),
                qm_region_atoms=tuple(args.qm_region_atom),
                qm2_region_atoms=tuple(args.qm2_region_atom),
                mm_region_atoms=tuple(args.mm_region_atom),
                oniom_atom_types=tuple(args.oniom_atom_type),
                oniom_low_backend=str(args.oniom_low_backend or ""),
                topology_bonds=tuple(
                    tuple(int(part) for part in str(value).replace(":", "-").split("-", 1))
                    for value in args.topology_bond
                ),
                electrostatic_embedding=bool(args.electrostatic_embedding),
                link_atom_scale=float(args.link_atom_scale),
            )
            try:
                settings = workflow.prepare_qm_settings(settings)
            except BasisSetConfirmationRequired as exc:
                print(f"Keymaker: {exc}")
                if args.approve_basis_download:
                    settings = replace(settings, basis_download_confirmed=True)
                    settings = workflow.prepare_qm_settings(settings)
                elif not sys.stdin.isatty():
                    print(
                        "Keymaker: rerun with --approve-basis-download to authorize "
                        "the Basis Set Exchange download."
                    )
                    return 1
                else:
                    answer = input(
                        "Keymaker: download and cache this basis from Basis Set Exchange? [y/N]: "
                    )
                    if answer.strip().casefold() not in {"y", "yes", "s", "si", "sì"}:
                        print(
                            "Keymaker: basis download was not authorized; no calculation was started."
                        )
                        return 1
                    settings = replace(settings, basis_download_confirmed=True)
                    settings = workflow.prepare_qm_settings(settings)
            restart_cycles = int(workflow.state.restart_count)
            while True:
                prepared_launch = workflow.prepare_link_calculation(settings)
                authorization = _authorize_link_cli(
                    prepared_launch,
                    approved_digest=args.authorize_launch_plan_sha256,
                    legacy_explicit=args.approve_costly,
                )
                if authorization is None:
                    print(
                        "Keymaker: LINK was not authorized; no backend calculation was started."
                    )
                    return 1
                workflow.authorize_link(prepared_launch, authorization)
                state = workflow.wait_for_idle(timeout=args.optimization_timeout)
                if (
                    state.phase == "awaiting_link_confirmation"
                    and int(state.restart_count) > restart_cycles
                ):
                    restart_cycles = int(state.restart_count)
                    print(
                        "Keymaker: LINK plateau detected; ORACLE and SMITH were "
                        f"re-run before restart {restart_cycles}."
                    )
                    # The accepted geometry has a new topology/chart.  Rebuild
                    # the exact launch plan and require a fresh authorization.
                    settings = replace(settings, resume=False)
                    continue
                break
        finally:
            workflow.close()
    except (OSError, RuntimeError, ValueError, TimeoutError) as exc:
        print(f"Keymaker: ORACLE → SMITH → LINK stopped: {exc}")
        return 1
    if args.json:
        print(json.dumps(asdict(state), indent=2, sort_keys=True))
    else:
        print(f"Keymaker: {state.message}")
        if state.phase == "completed":
            print(f"Final optimized project: {state.optimized_xyzin}")
            print(f"LINK summary: {state.link_summary}")
    return 0 if state.phase == "completed" else 1


def _run_msr_refinement(args: argparse.Namespace) -> int:
    from .semiexperimental_refinement import MsrRefinementWorkflow

    try:
        workflow = MsrRefinementWorkflow(args.project_root)
        try:
            workflow.start(
                args.msr,
                fit_regularization_scale=args.msr_fit_regularization_scale,
                excluded_rotational_constants=tuple(args.msr_exclude_rotational_constant),
            )
            state = workflow.wait(timeout=args.optimization_timeout)
        finally:
            workflow.close()
    except (OSError, RuntimeError, ValueError, TimeoutError) as exc:
        print(f"Keymaker: MSR → MORPHEUS stopped: {exc}")
        return 1
    if args.json:
        print(json.dumps(asdict(state), indent=2, sort_keys=True))
    else:
        print(f"Keymaker: {state.message}")
        if state.phase == "completed":
            print(f"Semiexperimental geometry: {state.geometry}")
            print(f"Coauthor LaTeX: {state.latex_report}")
            print(f"Coauthor PDF: {state.pdf_report}")
            print(f"Reliability contract: {state.reliability}")
            print(f"Free/constrained fit contract: {state.fit_comparison}")
    return 0 if state.phase == "completed" else 1


def _run_ring_reconstruction(args: argparse.Namespace) -> int:
    from .owner_engines.ring_reconstruction import RingReconstructionSettings, RingReconstructionWorkflow

    if args.structure is None:
        print("Keymaker: --structure is required with --ring-target-cp.")
        return 2
    if args.ring_output_dir is None:
        print("Keymaker: --ring-output-dir is required with --ring-target-cp.")
        return 2
    try:
        state = RingReconstructionWorkflow().run(
            RingReconstructionSettings(
                source=args.structure,
                target_cp_components=tuple(
                    float(value) for value in args.ring_target_cp.replace(",", " ").split()
                ),
                output_dir=args.ring_output_dir,
                ring_index=args.ring_index - 1,
                angle_weights=tuple(
                    float(value) for value in args.ring_angle_weights.replace(",", " ").split()
                ),
            )
        )
    except (OSError, RuntimeError, ValueError, IndexError) as exc:
        print(f"Keymaker: ring reconstruction failed: {exc}")
        return 1
    payload = asdict(state)
    payload["output_geometry"] = str(state.output_geometry)
    payload["manifest"] = str(state.manifest)
    if args.json:
        print(json.dumps(payload, indent=2, sort_keys=True))
    else:
        outcome = "accepted" if state.accepted else "rejected by validation"
        print(f"Keymaker: ring reconstruction {outcome}.")
        print(f"Keymaker: complete geometry: {state.output_geometry}")
        print(f"Keymaker: audit manifest: {state.manifest}")
    return 0 if state.accepted else 1


def _run_std2_geometry(args: argparse.Namespace) -> int:
    from matrix_core import CalculationResources, authorize_calculation_launch, calculation_launch_plan_lines
    from matrix_link import STD2Settings
    from matrix_link.std2_workflow import prepare_std2_geometry, run_std2_geometry

    try:
        if args.execution != "local" or args.backend not in {"auto", "std2"}:
            raise ValueError("std2 geometry workflows require local execution and backend std2 or auto")
        if args.structure is None or args.std2_reference_config is None or args.std2_workdir is None:
            raise ValueError("supply --structure, --std2-reference-config and --std2-workdir")
        if args.std2_style is None or args.backend_memory_gb is None:
            raise ValueError("supply --std2-style and --backend-memory-gb")
        reference = json.loads(args.std2_reference_config.read_text())
        plan = prepare_std2_geometry(
            args.structure, args.std2_workdir,
            settings=STD2Settings(args.std2_style, args.std2_method, args.std2_exchange,
                                  args.std2_rsh_preset, args.std2_window_ev, args.std2_selection_exponent),
            reference=reference, target_state_id=args.electronic_state,
            resources=CalculationResources(1, args.std2_threads, args.backend_memory_gb),
            operation="hessian" if args.std2_hessian else "optimization",
            coordinate_kind=args.coordinate_kind, maximum_steps=args.max_steps,
            charge=args.charge, multiplicity=args.multiplicity,
            gradient_step_bohr=args.std2_gradient_step_bohr,
            hessian_step_bohr=args.std2_hessian_step_bohr,
            executable=args.executable or None,
        )
        for line in calculation_launch_plan_lines(plan):
            print(f"Keymaker: {line}")
        if not args.authorize_launch_plan_sha256:
            print("Keymaker: prepared; authorize the displayed exact launch-plan digest to execute")
            return 0
        result = run_std2_geometry(plan, launch_authorization=authorize_calculation_launch(
            plan, approved_plan_sha256=args.authorize_launch_plan_sha256,
            authorized_by="keymaker-cli-user",
        ))
    except (OSError, RuntimeError, ValueError) as exc:
        print(f"Keymaker: std2 geometry workflow failed: {exc}")
        return 1
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


def _run_std2_spectrum(args: argparse.Namespace) -> int:
    from matrix_core import (
        CalculationResources, authorize_calculation_launch, calculation_launch_plan_lines,
    )
    from matrix_link import STD2Settings, prepare_std2_spectrum, evaluate_std2_spectrum

    try:
        if args.execution != "local":
            raise ValueError("run this std2 protocol on the target host; remote staging is not configured")
        if args.backend not in {"auto", "std2"}:
            raise ValueError("--std2-spectrum requires --backend std2 or auto")
        if args.std2_molden is None or args.std2_workdir is None or args.std2_style is None:
            raise ValueError("supply --std2-molden, --std2-workdir and --std2-style")
        if args.backend_memory_gb is None:
            raise ValueError("supply --backend-memory-gb")
        settings = STD2Settings(
            molden_style=args.std2_style, method=args.std2_method,
            exact_exchange=args.std2_exchange, rsh_preset=args.std2_rsh_preset,
            energy_window_ev=args.std2_window_ev,
            selection_exponent=args.std2_selection_exponent,
        )
        plan = prepare_std2_spectrum(
            args.std2_molden, args.std2_workdir, settings=settings,
            resources=CalculationResources(1, args.std2_threads, args.backend_memory_gb),
            executable=args.executable or None,
        )
        for line in calculation_launch_plan_lines(plan):
            print(f"Keymaker: {line}")
        if not args.authorize_launch_plan_sha256:
            print("Keymaker: prepared; use --authorize-launch-plan-sha256 with the displayed digest to execute")
            return 0
        authorization = authorize_calculation_launch(
            plan, approved_plan_sha256=args.authorize_launch_plan_sha256,
            authorized_by="keymaker-cli-user",
        )
        result = evaluate_std2_spectrum(
            plan, launch_authorization=authorization, timeout=args.timeout,
        )
    except (OSError, RuntimeError, ValueError) as exc:
        print(f"Keymaker: std2 failed: {exc}")
        return 1
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


def _authorize_link_cli(
    prepared,
    *,
    approved_digest: str,
    legacy_explicit: bool,
) -> object | None:
    from matrix_core import (
        CalculationLaunchError,
        authorize_calculation_launch,
        calculation_launch_plan_lines,
    )

    settings = prepared.settings
    location = settings.remote_host if settings.execution == "remote" else "this machine"
    print(
        "Keymaker: prepared calculation: "
        f"LINK/{settings.backend}, {settings.method}/{settings.basis}, on {location}."
    )
    if settings.backend_reason:
        print(f"Keymaker: {settings.backend_reason}")
    if settings.basis_file:
        print(f"Keymaker: Basis Set Exchange artifact: {settings.basis_file}")
    for line in calculation_launch_plan_lines(prepared.launch_plan):
        print(f"Keymaker: {line}")
    digest = str(approved_digest).strip().lower()
    if digest:
        try:
            return authorize_calculation_launch(
                prepared.launch_plan,
                approved_plan_sha256=digest,
                authorized_by="keymaker-cli-user",
            )
        except CalculationLaunchError as exc:
            print(f"Keymaker: {exc}")
            return None
    if not sys.stdin.isatty():
        if legacy_explicit:
            print("Keymaker: --approve-costly is not plan-specific and cannot authorize execution.")
        print(
            "Keymaker: rerun with --authorize-launch-plan-sha256 set to the exact "
            "digest displayed above."
        )
        return None
    if settings.execution == "remote":
        print("Keymaker: ensure the required VPN is active before authorizing SSH access.")
    answer = input("Keymaker: authorize this potentially costly calculation? [y/N]: ")
    if answer.strip().casefold() not in {"y", "yes", "s", "si", "sì"}:
        return None
    return authorize_calculation_launch(
        prepared.launch_plan,
        approved_plan_sha256=prepared.launch_plan.sha256,
        authorized_by="keymaker-cli-user",
    )


def _review_and_execute(command: list[str]) -> int:
    from matrix_core.entrypoints import matrix_command

    rendered = shlex.join(("matrix", *command))
    print(f"Keymaker: requested CLI action: {rendered}")
    approved = os.environ.get("MATRIX_KEYMAKER_APPROVED", "0") == "1"
    if not approved:
        if not sys.stdin.isatty():
            print("Keymaker: execution refused because interactive confirmation is unavailable.")
            return 2
        answer = input("Keymaker: execute this command? [y/N]: ").strip().casefold()
        approved = answer in {"y", "yes", "s", "si", "sì"}
    if not approved:
        print("Keymaker: command cancelled; no scientific action was started.")
        return 1
    print("Keymaker: confirmed. I am handing the reviewed action to MATRIX.")
    return subprocess.run((*matrix_command(), *command), check=False).returncode


def _find_matrix_root() -> Path:
    """Locate the checkout containing the operational maintenance tools."""
    for candidate in (Path.cwd(), Path(__file__).resolve(), *Path.cwd().parents):
        current = candidate if candidate.is_dir() else candidate.parent
        for root in (current, *current.parents):
            if (root / "tools" / "maintenance" / "clean_matrix_artifacts.sh").is_file():
                return root
    return Path.cwd()


def _keymaker_launcher_contract(
    *, scripts_dir: Path | None = None, executable: Path | None = None
) -> dict[str, object]:
    """Verify that both Keymaker surfaces belong to the active MATRIX runtime."""

    directory = scripts_dir or Path(sysconfig.get_path("scripts"))
    active_python = executable or Path(sys.executable)
    expected = {
        "matrix-keymaker": "matrix_gui.keymaker_cli",
        "matrix-keymaker-app": "matrix_gui.web_app",
    }
    launchers: dict[str, dict[str, object]] = {}
    for name, module in expected.items():
        path = directory / name
        body = path.read_text(encoding="utf-8") if path.is_file() else ""
        first_line = body.splitlines()[0] if body else ""
        launcher = {
            "path": str(path),
            "available": path.is_file(),
            "target": module,
            "target_consistent": f"from {module} import main" in body,
            "interpreter_consistent": first_line == f"#!{active_python}",
        }
        launcher["status"] = (
            "PASS"
            if launcher["available"]
            and launcher["target_consistent"]
            and launcher["interpreter_consistent"]
            else "FAIL"
        )
        launchers[name] = launcher
    return {
        "status": "PASS"
        if all(item["status"] == "PASS" for item in launchers.values())
        else "FAIL",
        "scripts_directory": str(directory),
        "launchers": launchers,
    }


def _runtime_doctor(*, as_json: bool = False) -> int:
    """Check the complete non-destructive Keymaker operating contract."""
    import importlib.util

    required = (
        "numpy",
        "scipy",
        "matrix_core",
        "matrix_chem",
        "matrix_oracle",
        "matrix_switch",
        "matrix_gui",
    )
    imports = {name: importlib.util.find_spec(name) is not None for name in required}
    matrix_home = Path(os.environ.get("MATRIX_HOME") or _find_matrix_root()).expanduser().resolve()
    keymaker_module = Path(__file__).resolve()
    expected_source = matrix_home / "packages" / "matrix-gui" / "src" / "matrix_gui"
    try:
        source_consistent = expected_source.samefile(keymaker_module.parent)
    except OSError:
        source_consistent = expected_source == keymaker_module.parent
    launcher_contract = _keymaker_launcher_contract()
    git_context = _doctor_git_context(matrix_home)
    lcb26 = _doctor_lcb26(matrix_home)
    capabilities = _doctor_capabilities(matrix_home)
    payload = {
        "schema": "matrix.keymaker.doctor.v2",
        "checked_at_utc": datetime.now(timezone.utc).isoformat(),
        "host": {
            "node": platform.node(),
            "system": platform.system(),
            "release": platform.release(),
        },
        "python": platform.python_version(),
        "executable": sys.executable,
        "architecture": platform.machine(),
        "implementation": platform.python_implementation(),
        "python_supported": sys.version_info
        >= ((3, 12) if platform.machine().casefold() in {"arm64", "aarch64"} else (3, 11)),
        "environment_prefix": sys.prefix,
        "interpreter_consistent": sys.prefix != getattr(sys, "base_prefix", sys.prefix)
        and not sys.executable.startswith("/usr/bin/"),
        "packages": imports,
        "package_errors": [name for name, available in imports.items() if not available],
        "matrix_home": str(matrix_home),
        "keymaker_module": str(keymaker_module),
        "source_consistent": source_consistent,
        "launcher_contract": launcher_contract,
        "git": git_context,
        "lcb26": lcb26,
        "capabilities": capabilities,
        "orchestrator_with_matrix": source_consistent and launcher_contract["status"] == "PASS",
    }
    payload["status"] = (
        "PASS"
        if payload["python_supported"]
        and payload["interpreter_consistent"]
        and not payload["package_errors"]
        and payload["orchestrator_with_matrix"]
        and git_context["status"] == "PASS"
        and lcb26["status"] == "PASS"
        and capabilities["status"] == "PASS"
        else "FAIL"
    )
    if as_json:
        print(json.dumps(payload, indent=2, sort_keys=True))
    else:
        print(f"Python {payload['python']} · {payload['architecture']} · {payload['status']}")
        print(f"Executable: {payload['executable']}")
        print(
            f"MATRIX: {payload['matrix_home']} · branch={git_context['branch']} · commit={git_context['commit']}"
        )
        print(
            f"Launchers: {launcher_contract['status']} · LCB26: {lcb26['status']} · capabilities: {capabilities['status']}"
        )
        print("Missing: " + (", ".join(payload["package_errors"]) or "none"))
        for issue in (*git_context["issues"], *lcb26["issues"], *capabilities["issues"]):
            print(f"Issue: {issue}")
    return 0 if payload["status"] == "PASS" else 2


def _doctor_git_context(root: Path) -> dict[str, object]:
    """Read repository identity without fetching, switching or modifying Git."""
    result: dict[str, object] = {"status": "FAIL", "branch": "", "commit": "", "issues": []}
    try:
        branch = subprocess.run(
            ["git", "-C", str(root), "branch", "--show-current"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        commit = subprocess.run(
            ["git", "-C", str(root), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        dirty = subprocess.run(
            ["git", "-C", str(root), "status", "--porcelain"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        issues = []
        if branch != "main":
            issues.append(f"active branch is {branch or '<detached>'}, expected main")
        if dirty:
            issues.append("checkout has uncommitted changes")
        result.update({"branch": branch, "commit": commit, "dirty": bool(dirty), "issues": issues})
        result["status"] = "PASS" if not issues else "FAIL"
    except (OSError, subprocess.CalledProcessError) as exc:
        result["issues"] = [f"cannot inspect Git checkout: {exc}"]
    return result


def _doctor_lcb26(root: Path) -> dict[str, object]:
    """Check LCB26 manifests, indexes and declared geometry checksums."""
    from matrix_core import sha256_file
    from matrix_oracle import LCB26ExploitationCatalog, LCB26_CATALOG_FAMILIES

    lcb26_root = root / "data" / "lcb26"
    required = (
        lcb26_root / "manifest.json",
        lcb26_root / "l1_geometries" / "manifest.json",
        lcb26_root / "enriched" / "lcb26.sqlite",
        lcb26_root / "enriched" / "index.json",
    )
    issues = [f"missing LCB26 resource: {path}" for path in required if not path.is_file()]
    checked_geometries = 0
    family_counts: dict[str, int] = {}
    if not issues:
        try:
            manifest = json.loads(required[0].read_text(encoding="utf-8"))
            l1_manifest = json.loads(required[1].read_text(encoding="utf-8"))
            index = json.loads(required[3].read_text(encoding="utf-8"))
            entries = list(manifest.get("entries", []))
            if int(manifest.get("l1_geometry_archive", {}).get("record_count", -1)) != len(
                l1_manifest.get("records", [])
            ):
                issues.append("LCB26 L1 geometry record count disagrees with its manifest")
            if int(index.get("record_count", -1)) != len(index.get("records", [])):
                issues.append("LCB26 enriched index record count is inconsistent")
            for entry in entries:
                geometry = str(entry.get("geometry", "")).strip()
                expected = str(entry.get("geometry_sha256", "")).strip().casefold()
                if not geometry or not expected:
                    issues.append(
                        f"LCB26 entry lacks geometry checksum: {entry.get('id', '<unknown>')}"
                    )
                    continue
                geometry_path = lcb26_root / geometry
                if not geometry_path.is_file():
                    issues.append(f"missing LCB26 geometry: {geometry_path}")
                    continue
                checked_geometries += 1
                if sha256_file(geometry_path).casefold() != expected:
                    issues.append(f"LCB26 geometry checksum mismatch: {geometry_path}")
            catalog = LCB26ExploitationCatalog(lcb26_root)
            for family in LCB26_CATALOG_FAMILIES:
                family_counts[family] = len(catalog.choices(family))
                if family_counts[family] == 0:
                    issues.append(f"Keymaker LCB26 family is empty: {family}")
        except (OSError, TypeError, ValueError, json.JSONDecodeError) as exc:
            issues.append(f"LCB26 manifest validation failed: {exc}")
    return {
        "status": "PASS" if not issues else "FAIL",
        "root": str(lcb26_root),
        "required_files": [str(path) for path in required],
        "checked_geometries": checked_geometries,
        "keymaker_family_counts": family_counts,
        "issues": issues,
    }


def _doctor_capabilities(root: Path) -> dict[str, object]:
    """Summarize registered capabilities; never probes or starts a backend."""
    from .capabilities import load_runtime_capabilities

    try:
        capabilities = load_runtime_capabilities(root)
        backends = [
            {
                "key": item.key,
                "available": item.available,
                "local": item.local,
                "remote_machines": list(item.remote_machines),
                "reason": item.reason,
            }
            for item in capabilities.backends
        ]
        remote_names = [
            item.name for item in capabilities.environment.remote_machines if item.enabled
        ]
        issues = [] if backends else ["no registered execution backend is available"]
        return {
            "status": "PASS" if not issues else "FAIL",
            "backends": backends,
            "registered_packages": len(capabilities.packages),
            "ready_packages": sum(item.available for item in capabilities.packages),
            "enabled_remote_machines": remote_names,
            "issues": issues,
        }
    except (OSError, RuntimeError, ValueError) as exc:
        return {
            "status": "FAIL",
            "backends": [],
            "issues": [f"capability profile unavailable: {exc}"],
        }


def main() -> None:
    raise SystemExit(run())


if __name__ == "__main__":
    main()
