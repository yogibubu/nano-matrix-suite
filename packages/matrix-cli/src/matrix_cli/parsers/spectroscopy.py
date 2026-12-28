"""Spectroscopy argument parsers for the MATRIX command suite."""

from __future__ import annotations

import argparse
from pathlib import Path


def add_commands(sub, *, root: Path) -> None:
    rovib = sub.add_parser(
        "lock",
        aliases=["rovib"],
        help="LOCK rovibrational and large-amplitude-motion utilities",
    )
    rovib_sub = rovib.add_subparsers(dest="rovib_command")
    vibronic = rovib_sub.add_parser('vibronic', help='TRINITY ESALC/GF two-state harmonic FC/HT spectra')
    vibronic.add_argument('configuration',type=Path)
    vibronic.add_argument('--out',type=Path,required=True)
    assignment = rovib_sub.add_parser('assign', help='QM-seeded coarse assignments and bounded progressive refinement')
    assignment.add_argument('configuration', type=Path)
    assignment.add_argument('--surface', type=Path, required=True)
    assignment.add_argument('--out', type=Path, required=True)
    assignment.add_argument('--checkpoint',type=Path)
    assignment.add_argument('--resume',type=Path)
    assignment.add_argument('--stage-limit',type=int)
    profile = rovib_sub.add_parser('profile-fit', help='Fit raw spectral channels with native Hamiltonian and Voigt response')
    profile.add_argument('configuration',type=Path)
    profile.add_argument('--surface',type=Path,required=True)
    profile.add_argument('--out',type=Path,required=True)
    campaign = rovib_sub.add_parser("qc-campaign", help="Advance a sequential QC acquisition campaign; never launch jobs")
    campaign.add_argument("configuration", type=Path)
    campaign.add_argument("--directory", type=Path, required=True)
    qc_cycle = rovib_sub.add_parser("qc-cycle", help="Prepare GDV points, collect results and refine the QM PES")
    qc_sub = qc_cycle.add_subparsers(dest="qc_cycle_command", required=True)
    qc_prepare = qc_sub.add_parser("prepare", help="Write registered GDV force inputs without launching them")
    qc_prepare.add_argument("request", type=Path)
    qc_prepare.add_argument("--directory", type=Path, required=True)
    qc_collect = qc_sub.add_parser("collect", help="Import normal GDV logs and FCHK gradients")
    qc_collect.add_argument("cycle", type=Path)
    qc_refine = qc_sub.add_parser("refine", help="Update the original QM prior using collected QC observations")
    qc_refine.add_argument("cycle", type=Path)
    qc_refine.add_argument("--out", type=Path)
    qc_refine.add_argument("--fit-request", type=Path)
    qc_refine.add_argument("--request-out", type=Path)
    staged_project = rovib_sub.add_parser(
        "project", help="Manage a reproducible explore/refine/validate LOCK project"
    )
    staged_sub = staged_project.add_subparsers(dest="lock_project_command")
    staged_create = staged_sub.add_parser("create", help="Create an exploratory LOCK project")
    staged_create.add_argument("--name", required=True)
    staged_create.add_argument("--identity", type=Path, required=True)
    staged_create.add_argument("--artifact-chain-sha256")
    staged_create.add_argument("--out", type=Path, required=True)
    staged_record = staged_sub.add_parser("record", help="Record the current stage result")
    staged_record.add_argument("project", type=Path)
    staged_record.add_argument("--stage", choices=("explore", "refine", "validate"), required=True)
    staged_record.add_argument("--artifacts", type=Path, required=True)
    staged_record.add_argument("--evidence", type=Path, required=True)
    staged_record.add_argument("--state-registry", type=Path, required=True)
    staged_record.add_argument("--parameter-registry", type=Path, required=True)
    staged_record.add_argument("--assignment-registry", type=Path)
    staged_record.add_argument("--out", type=Path)
    staged_promote = staged_sub.add_parser("promote", help="Apply scientific promotion gates")
    staged_promote.add_argument("project", type=Path)
    staged_promote.add_argument("--to", choices=("refine", "validate"), required=True)
    staged_promote.add_argument("--out", type=Path)
    staged_status = staged_sub.add_parser("status", help="Report stage and promotion readiness")
    staged_status.add_argument("project", type=Path)
    staged_status.add_argument("--out", type=Path)
    tunneling = rovib_sub.add_parser(
        "tunneling",
        help="Run the Meyer-Caminati large-amplitude tunneling/flexible-path solver",
    )
    tunneling_sub = tunneling.add_subparsers(dest="tunneling_command")
    tunneling_run = tunneling_sub.add_parser(
        "run", help="Analyze a Gaussian path and write tunneling levels/splittings"
    )
    tunneling_run.add_argument("log", type=Path)
    tunneling_run.add_argument("--outdir", type=Path, required=True)
    tunneling_run.add_argument("--figdir", type=Path)
    tunneling_run.add_argument("--prefix", default="meyer_caminati_tunneling")
    tunneling_run.add_argument(
        "--boundary", choices=("periodic", "nonperiodic"), default="periodic"
    )
    tunneling_run.add_argument(
        "--solver", choices=("fourier", "sinc-dvr", "gaussian"), default="fourier"
    )
    tunneling_run.add_argument("--levels", type=int, default=12)
    tunneling_run.add_argument("--workers", type=int, default=1)
    tunneling_run.add_argument("--no-rotconst", action="store_true")
    tunneling_run.add_argument("--no-cremer-pople", action="store_true")
    tunneling_run.add_argument(
        "--oracle-xyzin",
        type=Path,
        help="Frozen ORACLE/ESALC xyzin used to build the selected B/G block.",
    )
    tunneling_run.add_argument(
        "--esalc-coordinate", "--sonic-coordinate",
        dest="esalc_coordinate",
        action="append",
        default=[],
        metavar="LABEL_OR_INDEX",
        help="ESALC coordinate label or 1-based index; repeat once for a 2D scan contract.",
    )
    tunneling_run.add_argument("--check-only", action="store_true")
    tunneling_run.add_argument("--timeout", type=float)
    tunneling_json = tunneling_sub.add_parser(
        "from-json", help="Run a compact matrix.tunneling.request.v1 file"
    )
    tunneling_json.add_argument("request", type=Path)
    tunneling_json.add_argument("--timeout", type=float)
    tunneling_scan = tunneling_sub.add_parser(
        "esalc-scan", aliases=["sonic-scan"],
        help="Acquire a 1D/2D ORACLE/ESALC scan with MATRIX-GFN2",
    )
    tunneling_scan.add_argument("--oracle-xyzin", type=Path, required=True)
    tunneling_scan.add_argument(
        "--esalc-coordinate", "--sonic-coordinate",
        dest="esalc_coordinate",
        action="append",
        required=True,
    )
    tunneling_scan.add_argument("--outdir", type=Path, required=True)
    tunneling_scan.add_argument("--backend", default="matrix_gfn2")
    tunneling_scan.add_argument("--charge", type=int, default=0)
    tunneling_scan.add_argument("--multiplicity", type=int, default=1)
    tunneling_scan.add_argument("--step", type=float, default=0.10)
    tunneling_scan.add_argument("--points-each-side", type=int, default=6)
    tunneling_scan.add_argument(
        "--boundary",
        choices=("periodic", "nonperiodic"),
        default="periodic",
        help="LAM boundary condition; use nonperiodic for inversion or puckering paths",
    )
    tunneling_scan.add_argument(
        "--torsional-symmetry-order",
        type=int,
        default=1,
        help="Cn order for the first periodic ESALC coordinate",
    )
    tunneling_scan.add_argument(
        "--nuclear-spin-weights",
        type=float,
        nargs="+",
        default=(),
        help="One statistical weight for each torsional symmetry sector",
    )
    tunneling_scan.add_argument("--workers", type=int, default=1)
    tunneling_scan.add_argument(
        "--execution-backend",
        choices=("auto", "thread", "mpi", "gpu"),
        default="auto",
        help="Execution planner: automatic, threads, MPI, or GPU with safe fallback.",
    )
    tunneling_scan.add_argument(
        "--multimode",
        action="store_true",
        help="Write a tensor-DVR/MCTDH contract when more than two ESALC coordinates are selected.",
    )
    tunneling_scan.add_argument(
        "--multimode-surface",
        type=Path,
        help="Rectangular CSV surface for an actual multimode tensor-DVR solve.",
    )
    tunneling_scan.add_argument(
        "--adaptive",
        action="store_true",
        help="Enable adaptive refinement metadata/planning for high-curvature scan regions.",
    )
    tunneling_scan.add_argument(
        "--interpolation-factor",
        type=int,
        default=1,
        help="Refine the complete 2D PES and metric before the DVR solve.",
    )
    tunneling_scan.add_argument(
        "--vibin",
        type=Path,
        help="Optional vibin file used to export normal-mode Coriolis parameters for LOCK.",
    )
    tunneling_scan.add_argument(
        "--remote-host", help="Write a plan-only SSH bundle for a remote ESALC run."
    )
    tunneling_scan.add_argument("--no-resume", action="store_true")
    tunneling_scan.add_argument(
        "--solve-lock",
        action="store_true",
        help="Continue from the generated TRINITY surface through LOCK levels and lines",
    )
    tunneling_scan.add_argument("--lock-j-max", type=int, default=10)
    tunneling_scan.add_argument("--lock-lam-states", type=int, default=12)
    tunneling_scan.add_argument("--lock-levels-per-j", type=int, default=128)
    tunneling_scan.add_argument("--lock-dipole", type=float, nargs=3)
    tunneling_scan.add_argument("--lock-temperature-k", type=float)
    tunneling_scan.add_argument("--lock-maximum-lam-state", type=int)
    rovib_summary = rovib_sub.add_parser("summarize", help="Summarize rovib sections")
    rovib_summary.add_argument("xyzin", type=Path)
    operator_manifest = rovib_sub.add_parser(
        "operator-manifest",
        help="Derive and audit the LOCK Studio operator manifest",
    )
    operator_manifest.add_argument("xyzin", type=Path)
    operator_manifest.add_argument("--out", type=Path, required=True)
    operator_manifest.add_argument("--audit", type=Path, required=True)
    operator_manifest.add_argument("--reference-j", type=int, default=4)
    morpheus_handoff = rovib_sub.add_parser(
        "morpheus-handoff",
        help="Convert multiple LOCK isotopologue fits to MORPHEUS observations",
    )
    morpheus_handoff.add_argument("request", type=Path)
    morpheus_handoff.add_argument("--out", type=Path, required=True)
    rovib_rotational = rovib_sub.add_parser(
        "rotational", help="Compute and store the rotational state from equilibrium geometry"
    )
    rovib_rotational.add_argument("xyzin", type=Path)
    rovib_rotational.add_argument("--out", type=Path, help="Rotational analysis report")
    rovib_rotational.add_argument("--no-report", action="store_true")
    rovib_rotational.add_argument("--no-vibrational-analysis", action="store_true")
    rovib_rotational.add_argument("--coriolis-threshold-cm1", type=float, default=1.0)
    rovib_vibin = rovib_sub.add_parser("vibin", help="Build vibin from FCHK")
    rovib_vibin.add_argument("xyzin", type=Path)
    rovib_vibin.add_argument("--fchk", type=Path, required=True)
    rovib_vibin.add_argument("--workdir", type=Path)
    rovib_vibin.add_argument("--no-project-tr", action="store_true")
    rovib_vibin.add_argument("--no-update-vibrational", action="store_true")
    rovib_coriolis = rovib_sub.add_parser("coriolis", help="Compute sparse Coriolis terms")
    rovib_coriolis.add_argument("xyzin", type=Path)
    rovib_coriolis.add_argument("--vibin", type=Path)
    rovib_coriolis.add_argument("--threshold-cm1", type=float, default=1.0)
    rovib_coriolis.add_argument("--all-pairs", action="store_true")
    rovib_coriolis.add_argument("--append-vibin", action="store_true")
    rovib_coriolis.add_argument("--out", type=Path)
    rovib_qcent = rovib_sub.add_parser("qcent", help="Compute quartic centrifugal distortion")
    rovib_qcent.add_argument("xyzin", type=Path)
    rovib_qcent.add_argument("--vibin", type=Path)
    rovib_qcent.add_argument("--append-vibin", action="store_true")
    rovib_qcent.add_argument("--out", type=Path)
    rovib_one_mode = rovib_sub.add_parser(
        "one-mode", help="Gaussian-aligned dI/dQ, I(Q) and 1/I(Q) diagnostic"
    )
    rovib_one_mode.add_argument("--log", type=Path, required=True)
    rovib_one_mode.add_argument("--fchk", type=Path, required=True)
    rovib_one_mode.add_argument("--mode", type=int, required=True)
    rovib_one_mode.add_argument("--qmax", type=float, default=1.0)
    rovib_one_mode.add_argument("--nq", type=int, default=101)
    rovib_one_mode.add_argument("--axis", choices=("A", "B", "C"))
    rovib_one_mode.add_argument("--quartic-cm1", type=float, default=0.0)
    rovib_one_mode.add_argument("--basis-size", type=int, default=32)
    rovib_one_mode.add_argument("--out", type=Path)
    rovib_external = rovib_sub.add_parser(
        "import-external", help="Import CeDiTT/alpha-resonance JSON or CeDiTT CSV"
    )
    rovib_external.add_argument("xyzin", type=Path)
    rovib_external.add_argument("payload", type=Path)
    lock_rotor_input = rovib_sub.add_parser(
        "rotor-input", aliases=["wmsrot-input"],
        help="Export a LOCK rotor input in the supported compatibility text format",
    )
    lock_rotor_input.add_argument("xyzin", type=Path)
    lock_rotor_input.add_argument("--out", type=Path)
    lock_rotor_input.add_argument("--j-min", type=int, default=0)
    lock_rotor_input.add_argument("--j-max", type=int, default=30)
    lock_rotor_input.add_argument("--auto-estimate-j-range", action="store_true")
    lock_rotor_input.add_argument("--reduction", choices=("A", "S"))
    lock_rotor_spectrum = rovib_sub.add_parser(
        "rotor-spectrum", aliases=["wmsrot-run"],
        help="Run the native LOCK rotational-spectrum backend",
    )
    lock_rotor_spectrum.add_argument("xyzin", type=Path)
    lock_rotor_spectrum.add_argument("--out", type=Path, required=True)
    lock_rotor_spectrum.add_argument("--plot", type=Path)
    lock_rotor_spectrum.add_argument("--table", type=Path, help="Write a LaTeX transition table")
    lock_rotor_spectrum.add_argument("--fwhm-mhz", type=float, default=0.0)
    lock_rotor_spectrum.add_argument("--no-write-section", action="store_true")
    lock_rotor_spectrum.add_argument("--j-min", type=int, default=0)
    lock_rotor_spectrum.add_argument("--j-max", type=int, default=30)
    lock_rotor_spectrum.add_argument("--intensity-cut", type=float, default=1.0e-20)
    lock_rotor_spectrum.add_argument("--reduction", choices=("A", "S"))
    lock_rotor_spectrum.add_argument("--no-a-type", action="store_true")
    lock_rotor_spectrum.add_argument("--no-b-type", action="store_true")
    lock_rotor_spectrum.add_argument("--no-c-type", action="store_true")
    lock_spin_hyperfine = rovib_sub.add_parser(
        "spin-hyperfine",
        help="Solve field-free electron-spin and multinuclear hyperfine levels",
    )
    lock_spin_hyperfine.add_argument("xyzin", type=Path, help="Rotational xyzin input")
    lock_spin_hyperfine.add_argument(
        "model",
        type=Path,
        nargs="?",
        help="LOCK spin/hyperfine JSON model; omit to read #SPIN_HYPERFINE",
    )
    lock_spin_hyperfine.add_argument("--out", type=Path, required=True, help="Resolved-level JSON")
    lock_spin_hyperfine.add_argument("--n-min", type=int, default=0)
    lock_spin_hyperfine.add_argument("--n-max", type=int, default=10)
    lock_spin_hyperfine.add_argument("--f-max", type=float)
    lock_spin_hyperfine.add_argument("--levels-per-f", type=int)
    lock_spin_hyperfine.add_argument("--representation", default="Ir")
    lock_spin_hyperfine.add_argument(
        "--lam-surface",
        type=Path,
        help="Contract the spin Hamiltonian on a LOCK DVR/LAM surface",
    )
    lock_spin_hyperfine.add_argument("--lam-states", type=int, default=12)
    lock_spin_hyperfine.add_argument("--lam-levels-per-n", type=int)
    lock_spin_hyperfine.add_argument(
        "--workers", type=int, default=1, help="Parallel independent F blocks"
    )
    lock_spin_hyperfine.add_argument(
        "--dipole-debye",
        type=float,
        nargs=3,
        metavar=("MU_A", "MU_B", "MU_C"),
        help="Add hyperfine-resolved E1 intensities for the a,b,c dipole components",
    )
    lock_spin_hyperfine.add_argument("--temperature-k", type=float)
    lock_spin_hyperfine.add_argument(
        "--dipole-au", type=float, nargs=3, metavar=("MU_A", "MU_B", "MU_C")
    )
    lock_spin_hyperfine.add_argument("--intensity-cut", type=float, default=0.0)
    lock_spin_hyperfine.add_argument(
        "--assembly-backend", choices=("auto", "python", "compiled"), default="auto"
    )
    lock_spin_hyperfine.add_argument(
        "--diagonalizer-backend",
        choices=("auto", "numpy", "scipy", "cpu", "gpu"),
        default="auto",
    )
    lock_fit_spectrum = rovib_sub.add_parser(
        "fit-spectrum",
        help="Fit an assigned rotational/fine/hyperfine spectrum by weighted nonlinear least squares",
    )
    lock_fit_spectrum.add_argument("xyzin", type=Path, help="Rotational xyzin input")
    lock_fit_spectrum.add_argument("request", type=Path, help="LOCK spectral-fit JSON request")
    lock_fit_spectrum.add_argument(
        "--model",
        type=Path,
        help="LOCK spin/hyperfine model; omit to read #SPIN_HYPERFINE or use a closed-shell model",
    )
    lock_fit_spectrum.add_argument("--out", type=Path, required=True, help="Fit-result JSON")
    lock_fit_spectrum.add_argument("--catalog", type=Path, help="Observed/calculated CSV")
    lock_fit_spectrum.add_argument("--plot", type=Path, help="Residual diagnostic plot")
    lock_fit_spectrum.add_argument(
        "--fitted-model", type=Path, help="Optional fitted spin/hyperfine model JSON"
    )
    lock_fit_spectrum.add_argument(
        "--fitted-xyzin", type=Path, help="Optional xyzin containing all fitted constants"
    )
    lock_fit_spectrum.add_argument("--representation", default="Ir")
    lock_fit = rovib_sub.add_parser(
        "fit",
        help="Fit an assigned line table with concise parameter names",
    )
    lock_fit.add_argument("xyzin", type=Path, help="Rotational xyzin input")
    lock_fit.add_argument("lines", type=Path, help="Assigned CSV/TSV, JSON, or SPFIT .lin file")
    lock_fit.add_argument(
        "--vary",
        nargs="+",
        required=True,
        help="Parameters such as A B C DJ EPS aF:H chi_aa:14N",
    )
    lock_fit.add_argument("--model", type=Path, help="Optional LOCK spin/hyperfine model")
    lock_fit.add_argument("--out", type=Path, required=True, help="Fit-result JSON")
    lock_fit.add_argument("--catalog", type=Path, help="Observed/calculated CSV")
    lock_fit.add_argument("--plot", type=Path, help="Residual diagnostic plot")
    lock_fit.add_argument("--fitted-xyzin", type=Path, help="Write a ready-to-use fitted xyzin")
    lock_fit.add_argument("--request-out", type=Path, help="Save the generated advanced request")
    lock_fit.add_argument("--format", choices=("auto", "table", "json", "spfit"), default="auto")
    lock_fit.add_argument("--loss", choices=("linear", "soft_l1", "huber"), default="linear")
    lock_fit.add_argument("--outlier-threshold", type=float, default=4.0)
    lock_fit.add_argument("--representation", default="Ir")
    lock_fit_lam = rovib_sub.add_parser(
        "fit-lam", help="Fit assigned torsion-rotation lines to a LOCK DVR surface"
    )
    lock_fit_lam.add_argument("surface", type=Path)
    lock_fit_lam.add_argument("request", type=Path)
    lock_fit_lam.add_argument("--out", type=Path, required=True)
    lock_fit_lam.add_argument("--fitted-surface", type=Path, required=True)
    lock_fit_global = rovib_sub.add_parser(
        "fit-global", help="Fit shared parameters across datasets and isotopologues"
    )
    lock_fit_global.add_argument(
        "request", type=Path, help="Global fit JSON containing systems, datasets, and variables"
    )
    lock_fit_global.add_argument("--out", type=Path, required=True, help="Global fit result JSON")
    lock_fit_effective = rovib_sub.add_parser(
        "fit-effective",
        help="Fit contracted rovibronic or Stark/Zeeman Hamiltonians",
    )
    lock_fit_effective.add_argument("model", type=Path, help="LOCK effective-model JSON")
    lock_fit_effective.add_argument("request", type=Path, help="Assigned effective-fit JSON")
    lock_fit_effective.add_argument("--out", type=Path, required=True, help="Fit-result JSON")
    lock_fit_effective.add_argument(
        "--fitted-model", type=Path, help="Optional fitted effective-model JSON"
    )
    lock_predict = rovib_sub.add_parser(
        "predict",
        help="Build an intensity and uncertainty annotated catalog from a LOCK fit",
    )
    lock_predict.add_argument("fit_result", type=Path, help="LOCK spectral-fit result JSON")
    lock_predict.add_argument("--out", type=Path, required=True, help="Predictive catalog JSON")
    lock_predict.add_argument("--csv", type=Path, help="Optional flat line-list CSV")
    lock_predict.add_argument("--n-max", type=int, default=10)
    lock_predict.add_argument(
        "--completeness-n-max",
        type=int,
        help="Larger N cutoff used to estimate partition-function completeness",
    )
    lock_predict.add_argument("--temperature-k", type=float, default=300.0)
    lock_predict.add_argument(
        "--dipole-debye", type=float, nargs=3, required=True, metavar=("MU_A", "MU_B", "MU_C")
    )
    lock_predict.add_argument("--intensity-cut", type=float, default=0.0)
    lock_predict.add_argument(
        "--workers", type=int, default=1, help="Parallel independent hyperfine blocks"
    )
    lock_predict.add_argument(
        "--assembly-backend", choices=("auto", "python", "compiled"), default="auto"
    )
    lock_predict.add_argument(
        "--diagonalizer-backend",
        choices=("auto", "numpy", "scipy", "cpu", "gpu"),
        default="auto",
    )
    lock_contracted = rovib_sub.add_parser(
        "contracted-rovib",
        help="Solve a TRINITY contracted vibrational/polyad model with LOCK rotation",
    )
    lock_contracted.add_argument("model", type=Path)
    lock_contracted.add_argument("--out", type=Path, required=True)
    lock_contracted.add_argument("--lines", type=Path)
    lock_contracted.add_argument("--j-min", type=int, default=0)
    lock_contracted.add_argument("--j-max", type=int, default=10)
    lock_contracted.add_argument("--levels-per-j", type=int)
    lock_contracted.add_argument("--temperature-k", type=float)
    lock_contracted.add_argument("--intensity-cut", type=float, default=0.0)
    lock_fields = rovib_sub.add_parser(
        "fields",
        help="Diagonalize Stark and Zeeman interactions in resolved M_F blocks",
    )
    lock_fields.add_argument("xyzin", type=Path)
    lock_fields.add_argument("model", type=Path, nargs="?")
    lock_fields.add_argument("--out", type=Path, required=True)
    lock_fields.add_argument("--field-model-out", type=Path)
    lock_fields.add_argument("--n-min", type=int, default=0)
    lock_fields.add_argument("--n-max", type=int, default=5)
    lock_fields.add_argument("--dipole-debye", type=float, nargs=3, required=True)
    lock_fields.add_argument("--electric-field-v-cm", type=float, default=0.0)
    lock_fields.add_argument("--magnetic-field-t", type=float, default=0.0)
    lock_fields.add_argument(
        "--electric-field-vector-v-cm",
        type=float,
        nargs=3,
        metavar=("EX", "EY", "EZ"),
        help="Arbitrary laboratory electric-field vector; activates full M_F mixing",
    )
    lock_fields.add_argument(
        "--magnetic-field-vector-t",
        type=float,
        nargs=3,
        metavar=("BX", "BY", "BZ"),
        help="Arbitrary laboratory magnetic-field vector; activates full M_F mixing",
    )
    lock_fields.add_argument(
        "--polarization",
        type=float,
        nargs=3,
        default=(0.0, 0.0, 1.0),
        metavar=("PX", "PY", "PZ"),
    )
    lock_fields.add_argument("--electron-g", type=float, default=2.00231930436)
    lock_fields.add_argument("--lines", type=Path)
    lock_fields.add_argument("--temperature-k", type=float)
    lock_rovibronic = rovib_sub.add_parser(
        "rovibronic",
        help="Solve a contracted multi-electronic Hund-case-(a) Hamiltonian",
    )
    lock_rovibronic.add_argument("model", type=Path)
    lock_rovibronic.add_argument("--out", type=Path, required=True)
    lock_rovibronic.add_argument("--j-min", type=float, default=0.0)
    lock_rovibronic.add_argument("--j-max", type=float, default=10.0)
    lock_rovibronic.add_argument("--levels-per-block", type=int)
    lock_rovibronic.add_argument("--lines", type=Path)
    lock_rovibronic.add_argument("--temperature-k", type=float)
    lock_variational = rovib_sub.add_parser(
        "variational-rovibronic",
        help="Solve the common contracted LAM, electronic, spin and rotation Hamiltonian",
    )
    lock_variational.add_argument("model", type=Path, help="TRINITY contracted NPZ model")
    lock_variational.add_argument("--out", type=Path, required=True, help="LOCK result JSON")
    lock_variational.add_argument("--j-min", type=float, required=True)
    lock_variational.add_argument("--j-max", type=float, required=True)
    lock_variational.add_argument("--levels-per-block", type=int)
    lock_variational.add_argument("--lines", type=Path)
    lock_variational.add_argument("--temperature-k", type=float)
    lock_variational.add_argument("--intensity-cut", type=float, default=0.0)
    lock_variational.add_argument(
        "--assembly-backend", choices=("auto", "dense", "matrix-free"), default="auto"
    )
    lock_variational.add_argument("--matrix-free-threshold", type=int, default=256)
    lock_variational.add_argument(
        "--diagonalizer-backend",
        choices=("auto", "numpy", "scipy", "cpu", "gpu"),
        default="auto",
    )
    lock_calpgm = rovib_sub.add_parser(
        "fit-calpgm",
        help="Qualify assigned radical fits through the external CALPGM/SPFIT backend",
    )
    lock_calpgm.add_argument("parameter_file", type=Path)
    lock_calpgm.add_argument("line_file", type=Path)
    lock_calpgm.add_argument("--spfit", type=Path, required=True)
    lock_calpgm.add_argument("--validation-above-mhz", type=float, default=371000.0)
    lock_calpgm.add_argument("--timeout", type=float, default=300.0)
    lock_calpgm.add_argument("--out", type=Path, required=True)
    lock_calpgm_inventory = rovib_sub.add_parser(
        "inspect-calpgm",
        help="Discover and checksum a CALPGM project without molecule-specific setup",
    )
    lock_calpgm_inventory.add_argument("parameter_file", type=Path)
    lock_calpgm_inventory.add_argument("--line-file", type=Path)
    lock_calpgm_inventory.add_argument("--parameter-sha256")
    lock_calpgm_inventory.add_argument("--line-sha256")
    lock_calpgm_inventory.add_argument("--out", type=Path, required=True)
    lock_calpgm_map = rovib_sub.add_parser(
        "map-calpgm",
        help="Decode CALPGM aggregate nn labels from an SPFIT output file",
    )
    lock_calpgm_map.add_argument("fit_file", type=Path)
    lock_calpgm_map.add_argument("--out", type=Path, required=True)
    lock_calpgm_native = rovib_sub.add_parser(
        "native-calpgm",
        help="Solve native CALPGM blocks (reduced coupled-F basis for spinful models)",
    )
    lock_calpgm_native.add_argument("parameter_file", type=Path)
    lock_calpgm_native.add_argument("--fit-file", type=Path)
    lock_calpgm_native.add_argument("--f-min", type=int, default=0)
    lock_calpgm_native.add_argument("--f-max", type=int)
    lock_calpgm_native.add_argument("--j-min", type=int, default=0)
    lock_calpgm_native.add_argument("--j-max", type=int)
    lock_calpgm_native.add_argument("--levels-per-block", type=int, default=32)
    lock_calpgm_native.add_argument(
        "--n-max", type=int,
        help="Maximum rotational N retained in each coupled-F basis",
    )
    lock_calpgm_native.add_argument("--workers", type=int, default=1)
    lock_calpgm_native.add_argument("--matrix-free-threshold", type=int, default=1024)
    lock_calpgm_native.add_argument(
        "--factorized-backend", choices=("auto", "python", "compiled"), default="auto"
    )
    lock_calpgm_native.add_argument("--checkpoint", type=Path)
    lock_calpgm_native.add_argument("--dipole-debye", nargs=3, type=float)
    lock_calpgm_native.add_argument("--temperature-k", type=float, default=300.0)
    lock_calpgm_native.add_argument("--intensity-cut", type=float, default=0.0)
    lock_calpgm_native.add_argument("--lines", type=Path)
    lock_calpgm_native.add_argument("--out", type=Path, required=True)
    lock_calpgm_native_fit = rovib_sub.add_parser(
        "fit-calpgm-native",
        help="Fit native CALPGM level assignments with analytic derivatives",
    )
    lock_calpgm_native_fit.add_argument("parameter_file", type=Path)
    lock_calpgm_native_fit.add_argument("request", type=Path)
    lock_calpgm_native_fit.add_argument("--fit-file", type=Path)
    lock_calpgm_native_fit.add_argument("--checkpoint", type=Path)
    lock_calpgm_native_fit.add_argument("--out", type=Path, required=True)
    lock_qm_seed = rovib_sub.add_parser(
        "qm-seed",
        help="Build a robust blind LOCK LAM refinement from QM priors",
    )
    lock_qm_seed.add_argument("seed", type=Path)
    lock_qm_seed.add_argument("observations", type=Path)
    lock_qm_seed.add_argument("--out", type=Path, required=True)
    lock_qm_seed.add_argument("--lam-states", type=int, default=24)
    lock_qm_seed.add_argument("--validation-fraction", type=float, default=0.2)
    lock_qm_seed.add_argument("--workers", type=int, default=1)
    lock_coupled = rovib_sub.add_parser(
        "coupled",
        help="Solve one contracted LAM, rotation, spin, hyperfine and field model",
    )
    lock_coupled.add_argument("surface", type=Path)
    lock_coupled.add_argument("xyzin", type=Path)
    lock_coupled.add_argument("model", type=Path, nargs="?")
    lock_coupled.add_argument("--out", type=Path, required=True)
    lock_coupled.add_argument("--n-min", type=int, default=0)
    lock_coupled.add_argument("--n-max", type=int, default=5)
    lock_coupled.add_argument("--lam-states", type=int, default=12)
    lock_coupled.add_argument("--levels-per-n", type=int)
    lock_coupled.add_argument("--levels-per-f", type=int)
    lock_coupled.add_argument(
        "--spin-matrix-free", action=argparse.BooleanOptionalAction, default=None
    )
    lock_coupled.add_argument("--workers", type=int, default=1)
    lock_coupled.add_argument("--dipole-au", type=float, nargs=3)
    lock_coupled.add_argument("--electric-field-v-cm", type=float, default=0.0)
    lock_coupled.add_argument("--magnetic-field-t", type=float, default=0.0)
    lock_coupled.add_argument("--electron-g", type=float, default=2.00231930436)
    lock_coupled.add_argument("--lines", type=Path)
    lock_coupled.add_argument("--temperature-k", type=float)
    lock_lam_rot = rovib_sub.add_parser(
        "lam-rotation",
        help="Solve a DVR large-amplitude-motion surface coupled to overall rotation",
    )
    lock_lam_rot.add_argument("surface", type=Path, help="LOCK/TRINITY surface NPZ")
    lock_lam_rot.add_argument("--out", type=Path, required=True, help="Coupled-level JSON")
    lock_lam_rot.add_argument("--lines", type=Path, help="Optional transition line-list CSV")
    lock_lam_rot.add_argument("--j-min", type=int, default=0)
    lock_lam_rot.add_argument("--j-max", type=int, default=10)
    lock_lam_rot.add_argument("--lam-states", type=int, default=12)
    lock_lam_rot.add_argument("--primitive-basis", choices=("auto", "fourier", "dvr", "fourier-sine"), default="auto")
    lock_lam_rot.add_argument("--fourier-cutoffs", type=int, nargs="+", help="Harmonic cutoff per coordinate; -1 keeps the full axis (also for nonperiodic axes)")
    lock_lam_rot.add_argument("--cut-product-count", type=int, help="Retain the lowest cut-state products per LAM symmetry sector")
    lock_lam_rot.add_argument("--reuse-conjugate-sectors", action="store_true", help="Reuse verified time-reversed rotational sectors")
    lock_lam_rot.add_argument("--k-contraction-states", type=int, help="Retained LAM functions per K and translation sector")
    lock_lam_rot.add_argument(
        "--levels-per-j",
        type=int,
        default=128,
        help="Retain this many lowest levels per J; partial compiled diagonalization is used",
    )
    lock_lam_rot.add_argument("--representation", default="Ir")
    lock_lam_rot.add_argument(
        "--workers", type=int, default=1, help="Parallel independent J blocks"
    )
    lock_lam_rot.add_argument(
        "--assembly-backend", choices=("auto", "python", "compiled"), default="auto"
    )
    lock_lam_rot.add_argument(
        "--diagonalizer-backend",
        choices=("auto", "numpy", "scipy", "arpack", "cpu", "gpu"),
        default="auto",
    )
    lock_lam_rot.add_argument(
        "--rotational-xyzin",
        type=Path,
        help="Use its Watson quartic/sextic centrifugal-distortion constants",
    )
    lock_lam_rot.add_argument(
        "--dipole",
        type=float,
        nargs=3,
        metavar=("MU_A", "MU_B", "MU_C"),
        help="Constant a/b/c dipole components when the surface has no dipole field",
    )
    lock_lam_rot.add_argument(
        "--temperature-k",
        type=float,
        help="Apply Boltzmann populations and stimulated-emission factors to line intensities",
    )
    lock_lam_rot.add_argument(
        "--maximum-lam-state",
        type=int,
        help="Retain transitions through this torsional/LAM state within each symmetry sector",
    )
    lock_lam_rot.add_argument("--no-geometric-potential", action="store_true")
    lock_workflow = rovib_sub.add_parser(
        "workflow",
        help="Run a complete TRINITY-surface to LOCK-spectrum workflow",
    )
    lock_workflow.add_argument("surface", type=Path, help="TRINITY/LOCK surface NPZ")
    lock_workflow.add_argument("--outdir", type=Path, required=True)
    lock_workflow.add_argument("--j-min", type=int, default=0)
    lock_workflow.add_argument("--j-max", type=int, default=10)
    lock_workflow.add_argument("--lam-states", type=int, default=12)
    lock_workflow.add_argument("--primitive-basis", choices=("auto", "fourier", "dvr", "fourier-sine"), default="auto")
    lock_workflow.add_argument("--fourier-cutoffs", type=int, nargs="+", help="Harmonic cutoff per coordinate; -1 keeps the full axis")
    lock_workflow.add_argument("--cut-product-count", type=int, help="Retain the lowest cut-state products per LAM symmetry sector")
    lock_workflow.add_argument("--reuse-conjugate-sectors", action="store_true", help="Reuse verified time-reversed rotational sectors")
    lock_workflow.add_argument("--k-contraction-states", type=int, help="Retained LAM functions per K and translation sector")
    lock_workflow.add_argument("--levels-per-j", type=int, default=128)
    lock_workflow.add_argument("--representation", default="Ir")
    lock_workflow.add_argument(
        "--workers", type=int, default=1, help="Parallel independent J blocks"
    )
    lock_workflow.add_argument("--rotational-xyzin", type=Path)
    lock_workflow.add_argument("--dipole", type=float, nargs=3)
    lock_workflow.add_argument("--temperature-k", type=float)
    lock_workflow.add_argument("--maximum-lam-state", type=int)
    lock_workflow.add_argument(
        "--assembly-backend", choices=("auto", "python", "compiled"), default="auto"
    )
    lock_workflow.add_argument(
        "--diagonalizer-backend",
        choices=("auto", "numpy", "scipy", "arpack", "cpu", "gpu"),
        default="auto",
    )
    rovib_vib_spectrum = rovib_sub.add_parser(
        "vib-spectrum",
        help="Build a broadened IR/Raman/VCD/ROA spectrum from #VIBRATIONAL",
    )
    rovib_vib_spectrum.add_argument("xyzin", type=Path)
    rovib_vib_spectrum.add_argument(
        "--observable",
        choices=("IR", "RAMAN", "VCD", "ROA"),
        default="IR",
    )
    rovib_vib_spectrum.add_argument(
        "--source",
        choices=("harmonic", "anharmonic", "hybrid"),
        default="harmonic",
    )
    rovib_vib_spectrum.add_argument(
        "--level2-xyzin",
        type=Path,
        help="Level-2 xyzin used for hybrid harmonic(level1)+anharmonic correction(level2)",
    )
    rovib_vib_spectrum.add_argument("--csv", type=Path, required=True)
    rovib_vib_spectrum.add_argument("--plot", type=Path)
    rovib_vib_spectrum.add_argument("--peaks", type=Path)
    rovib_vib_spectrum.add_argument("--mode-match-csv", type=Path)
    rovib_vib_spectrum.add_argument("--min-mode-overlap", type=float, default=0.70)
    rovib_vib_spectrum.add_argument("--fwhm-cm1", type=float, default=10.0)
    rovib_vib_spectrum.add_argument("--step-cm1", type=float, default=1.0)
    rovib_vib_spectrum.add_argument(
        "--lineshape",
        choices=("gaussian", "lorentzian"),
        default="gaussian",
    )
    rovib_vib_spectrum.add_argument("--no-normalize", action="store_true")
    rovib_vib_compare = rovib_sub.add_parser(
        "vib-compare",
        help="Compare two vibrational spectra with mirror plotting for IR/Raman",
    )
    rovib_vib_compare.add_argument("xyzin", type=Path)
    rovib_vib_compare.add_argument(
        "second_xyzin",
        type=Path,
        nargs="?",
        help="Optional second xyzin file; defaults to the first file",
    )
    rovib_vib_compare.add_argument(
        "--observable",
        choices=("IR", "RAMAN", "VCD", "ROA"),
        default="IR",
    )
    rovib_vib_compare.add_argument(
        "--first-source",
        choices=("harmonic", "anharmonic", "hybrid"),
        default="harmonic",
    )
    rovib_vib_compare.add_argument(
        "--second-source",
        choices=("harmonic", "anharmonic", "hybrid"),
        default="anharmonic",
    )
    rovib_vib_compare.add_argument("--csv", type=Path, required=True)
    rovib_vib_compare.add_argument("--plot", type=Path)
    rovib_vib_compare.add_argument("--mode-match-csv", type=Path)
    rovib_vib_compare.add_argument("--min-mode-overlap", type=float, default=0.70)
    rovib_vib_compare.add_argument("--fwhm-cm1", type=float, default=10.0)
    rovib_vib_compare.add_argument("--step-cm1", type=float, default=1.0)
    rovib_vib_compare.add_argument(
        "--lineshape",
        choices=("gaussian", "lorentzian"),
        default="gaussian",
    )
    rovib_vib_compare.add_argument("--no-normalize", action="store_true")
    rovib_vib_compare.add_argument(
        "--no-mirror-second",
        action="store_true",
        help="Do not mirror the second spectrum even for IR/Raman",
    )
    rovib_nist_ir = rovib_sub.add_parser(
        "nist-ir",
        help="Download a NIST gas-phase IR JCAMP spectrum and convert it to CSV",
    )
    rovib_nist_ir.add_argument(
        "identifier",
        help="NIST ID, CAS registry number or molecule name",
    )
    rovib_nist_ir.add_argument("--out", type=Path, required=True)
    rovib_nist_ir.add_argument("--index", type=int, default=1)
    rovib_nist_ir.add_argument("--timeout", type=float, default=20.0)
    rovib_dos = rovib_sub.add_parser("dos", help="Build direct vibrational DOS from #VIBRATIONAL")
    rovib_dos.add_argument("xyzin", type=Path)
    rovib_dos.add_argument("--vmax", type=int, default=6)
    rovib_dos.add_argument("--emax", type=float, default=8000.0)
    rovib_dos.add_argument("--emin", type=float, default=0.0)
    rovib_dos.add_argument("--bin-cm1", type=float, default=50.0)
    rovib_dos.add_argument("--ncap", type=float, default=10.0)
    rovib_dos.add_argument("--temperature", type=float)
    rovib_dos.add_argument("--out", type=Path)
    rovib_dos.add_argument("--q-out", type=Path)
    rovib_dos.add_argument("--number-out", type=Path)
    rovib_dos.add_argument("--cache", type=Path)
    rovib_dos.add_argument("--no-cache", action="store_true")
    rovib_dos_rovib = rovib_sub.add_parser(
        "dos-rovib", help="Convolve vibrational and rotational DOS"
    )
    rovib_dos_rovib.add_argument("xyzin", type=Path)
    rovib_dos_rovib.add_argument("--vib-dos", type=Path)
    rovib_dos_rovib.add_argument("--out", type=Path)
    rovib_dos_rovib.add_argument("--rot-out", type=Path)
    rovib_dos_rovib.add_argument("--q-out", type=Path)
    rovib_dos_rovib.add_argument("--number-out", type=Path)
    rovib_dos_rovib.add_argument("--emax-rot", type=float)
    rovib_dos_rovib.add_argument("--jmax", type=int)
    thermo = sub.add_parser("thermo", help="Run thermochemistry from a MATRIX xyzin")
    thermo.add_argument("xyzin", type=Path)
    thermo.add_argument("--out", type=Path, help="Write the readable thermo report here")
    thermo.add_argument("--no-report", action="store_true", help="Do not write thermo.report")
    thermo.add_argument("--no-write-section", action="store_true", help="Do not update #THERMO")
    thermo.add_argument("--cutoff-cm1", type=float, default=10.0)
    thermo.add_argument("--keep-low-positive", action="store_true")
    kinetics = sub.add_parser("kinetics", help="Canonical TST and microcanonical RRKM kinetics")
    kinetics_sub = kinetics.add_subparsers(dest="kinetics_command")
    kinetics_master = kinetics_sub.add_parser(
        "master-equation", help="Run a single-host master equation from a molecular XYZIN"
    )
    kinetics_master.add_argument("xyzin", type=Path)
    kinetics_master.add_argument("--out", type=Path, help="Output XYZIN; default updates the input ME section")
    kinetics_single = kinetics_sub.add_parser(
        "single", help="Run one reaction channel using reactant and TS DOS"
    )
    kinetics_single.add_argument("reactant_xyzin", type=Path)
    kinetics_single.add_argument("transition_state_xyzin", type=Path)
    kinetics_single.add_argument("--reactant-dos", type=Path, required=True)
    kinetics_single.add_argument("--ts-dos", type=Path, required=True)
    kinetics_single.add_argument("--barrier-cm1", type=float, required=True)
    kinetics_single.add_argument(
        "--barrier-reference", choices=("zero_point",), default="zero_point"
    )
    kinetics_single.add_argument("--temperature", type=float)
    kinetics_single.add_argument("--network-id", default="network-1")
    kinetics_single.add_argument("--reaction-id", default="R1")
    kinetics_single.add_argument("--reactant-id", default="R")
    kinetics_single.add_argument("--ts-id", default="TS1")
    kinetics_single.add_argument("--product-id", default="P")
    kinetics_single.add_argument("--path-degeneracy", type=float, default=1.0)
    kinetics_single.add_argument("--tunneling", choices=("none", "wigner"), default="none")
    kinetics_single.add_argument("--imaginary-frequency-cm1", type=float)
    kinetics_single.add_argument("--rrkm-out", type=Path)
    kinetics_single.add_argument("--manifest", type=Path)
    kinetics_single.add_argument("--report", type=Path)
    kinetics_single.add_argument("--no-write-section", action="store_true")
    kinetics_collision = kinetics_sub.add_parser(
        "collision", help="Hard-sphere bimolecular collision rate"
    )
    kinetics_collision.add_argument("--mass-a-amu", type=float, required=True)
    kinetics_collision.add_argument("--mass-b-amu", type=float, required=True)
    kinetics_collision.add_argument("--radius-a-angstrom", type=float, required=True)
    kinetics_collision.add_argument("--radius-b-angstrom", type=float, required=True)
    kinetics_collision.add_argument("--temperature", type=float, required=True)
    kinetics_collision.add_argument(
        "--convention", choices=("matrix-reference", "standard"), default="matrix-reference"
    )
    kinetics_gorin = kinetics_sub.add_parser("gorin", help="Gorin -C6/r6 capture rate")
    kinetics_gorin.add_argument("--mass-a-amu", type=float, required=True)
    kinetics_gorin.add_argument("--mass-b-amu", type=float, required=True)
    kinetics_gorin.add_argument("--c6", type=float, required=True)
    kinetics_gorin.add_argument("--temperature", type=float, required=True)
    kinetics_nad = kinetics_sub.add_parser(
        "nonadiabatic", help="Spin-forbidden Landau-Zener TST rate"
    )
    kinetics_nad.add_argument("--reduced-mass-amu", type=float, required=True)
    kinetics_nad.add_argument("--spin-orbit-cm1", type=float, required=True)
    kinetics_nad.add_argument("--gradient-difference-ha-angstrom", type=float, required=True)
    kinetics_nad.add_argument("--crossing-energy-cm1", type=float, required=True)
    kinetics_nad.add_argument("--q-mecp", type=float, required=True)
    kinetics_nad.add_argument("--q-reactants", type=float, required=True)
    kinetics_nad.add_argument("--temperature", type=float, required=True)
    gf = sub.add_parser("gf", help="Run TRINITY harmonic analysis from a Cartesian Hessian")
    gf.add_argument("--fchk", type=Path)
    gf.add_argument(
        "--hessian-engine",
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
        ),
        help="Electronic-structure Hessian adapter used with --hessian-file",
    )
    gf.add_argument(
        "--hessian-file", type=Path, help="Cartesian Hessian source for --hessian-engine"
    )
    gf.add_argument("--hessian-cfour-grd", type=Path)
    gf.add_argument("--hessian-cfour-output", type=Path)
    gf.add_argument(
        "--hessian-xtb-geometry",
        type=Path,
        help="XYZ geometry matching the native xTB Hessian (default: sibling xtbopt.xyz)",
    )
    gf.add_argument(
        "--hessian-xtb-spectrum",
        type=Path,
        help="Native xTB vibspectrum companion used for frequency comparison",
    )
    gf.add_argument(
        "--hessian-xtb-output",
        type=Path,
        help="xTB output used to record the exact version and GFN Hamiltonian",
    )
    gf.add_argument(
        "--hessian-pyscf-input",
        type=Path,
        help="PySCF input script included in Hessian provenance by SHA-256",
    )
    gf.add_argument(
        "--write-hessian-section",
        action="store_true",
        help="Promote --hessian-engine/--hessian-file data into #CARTESIAN_HESSIAN before GF",
    )
    gf.add_argument("--xyzin", type=Path, help="Frozen MATRIX xyzin with a BUILT #GIC section")
    gf.add_argument("--out", type=Path, help="Write the TRINITY harmonic report")
    gf.add_argument("--csv-dir", type=Path, help="Write TRINITY harmonic CSV tables")
    gf.add_argument("--scale-file", type=Path)
    gf.add_argument("--scale", action="append", default=[])
    gf.add_argument(
        "--scale-class",
        action="append",
        default=[],
        help="Apply one Pulay factor to a named GIC class, name:factor:pattern|pattern",
    )
    gf.add_argument(
        "--scale-preview",
        "--dry-run-scaling",
        action="store_true",
        help="Print Pulay scaling assignments from #GIC and exit without running GF",
    )
    gf.add_argument("--local", action="store_true", help="Apply local force-field filtering")
    gf.add_argument("--symmetry-blocks", action="store_true", help="Solve separated irrep blocks")
    gf.add_argument(
        "--force-threshold", type=float, help="Zero internal force constants below threshold"
    )
    gf.add_argument(
        "--large-amplitude-frequency-cutoff-cm",
        type=float,
        default=250.0,
        help="Mark large-amplitude candidates active only below this local GF frequency",
    )
    gf.add_argument(
        "--large-amplitude-frequency-model",
        choices=("projected", "full", "diagonal-g", "separate"),
        default="projected",
        help=(
            "Large-amplitude block frequency model; projected uses "
            "the constrained metric inverse((G^-1)_SS)"
        ),
    )
    gf.add_argument(
        "--cv-correction",
        action="store_true",
        help="Apply the CV_radial Gaussian bond-length correction before building B/G",
    )
    gf.add_argument(
        "--cv-correction-sigma-scale",
        type=float,
        default=1.3,
        help="Scale factor multiplying covalent-radius sums in the CV_radial Gaussian",
    )
    gf.add_argument(
        "--cv-correction-threshold",
        type=float,
        default=0.9,
        help="Minimum CV_radial Gaussian weight required to correct a bond primitive",
    )
    gf.add_argument("--no-write-section", action="store_true", help="Do not update #GF_PED")
    gf.add_argument(
        "--subtract-electrostatic",
        action="store_true",
        help="Subtract CM5/synthon electrostatic Hessian terms before GF",
    )
    gf.add_argument(
        "--subtract-uff-vdw",
        action="store_true",
        help="Subtract UFF van der Waals Hessian terms before GF",
    )
    gf.add_argument(
        "--nonbonded-14-scale",
        type=float,
        default=0.5,
        help="Scale factor for 1-4 electrostatic and UFF-vdW terms",
    )
    vpt2_vci = sub.add_parser("vpt2-vci", help="Run VPT2/VCI from normalized MATRIX QFF data")
    vpt2_source = vpt2_vci.add_mutually_exclusive_group(required=True)
    vpt2_source.add_argument("--xyzin", type=Path, help="MATRIX xyzin containing #QFF")
    vpt2_source.add_argument("--fchk", type=Path, help="Gaussian FCHK adapter input")
    vpt2_source.add_argument("--qff-file", type=Path, help="Indexed QFF text adapter input")
    vpt2_source.add_argument(
        "--zaff-force-field",
        type=Path,
        help="Compiled ARCHITECT/ZAFF field to project onto a TRINITY normal-mode QFF",
    )
    vpt2_source.add_argument(
        "--collect", type=Path, help="Collect post-run VPT2/VCI outputs into #VPT2_VCI"
    )
    vpt2_vci.add_argument("--max-quanta", type=int, default=2)
    vpt2_vci.add_argument("--roots", type=int, default=10)
    vpt2_vci.add_argument("--vci-method", choices=("dense", "davidson"), default="dense")
    vpt2_vci.add_argument("--pt2-model", choices=("vpt2-vci", "hdcpt2"), default="vpt2-vci")
    vpt2_vci.add_argument(
        "--harmonic-mode",
        type=int,
        action="append",
        default=[],
        help="One-based mode treated harmonically with HDCPT2; repeat as needed",
    )
    vpt2_vci.add_argument("--run-dir", type=Path, help="Write report, CSV tables and manifest here")
    vpt2_vci.add_argument("--out", type=Path, help="Write the readable VPT2/VCI report")
    vpt2_vci.add_argument("--csv-dir", type=Path, help="Write VPT2/VCI CSV tables")
    vpt2_vci.add_argument(
        "--no-write", action="store_true", help="With --collect, do not update #VPT2_VCI"
    )
    vpt2_vci.add_argument(
        "--zaff-xyzin", type=Path, help="MATRIX xyzin defining the frozen local SONIC basis"
    )
    vpt2_vci.add_argument("--zaff-fit-amplitude", type=float, default=0.03)
    vpt2_vci.add_argument(
        "--zaff-fit-pairs", type=int, default=0, help="Paired training points; 0 selects by rank"
    )
    vpt2_vci.add_argument("--zaff-holdout-pairs", type=int, default=8)
    vpt2_vci.add_argument("--zaff-fit-seed", type=int, default=20260716)
    vpt2_vci.add_argument("--zaff-fit-workers", type=int, default=0)
    vpt2_vci.add_argument(
        "--zaff-qff-out", type=Path, help="Write the fitted one-based indexed QFF"
    )
    vpt2_vci.add_argument(
        "--zaff-fit-json", type=Path, help="Write coefficients, modes and fit diagnostics as JSON"
    )
    vpt2_vci.add_argument(
        "--zaff-fit-only", action="store_true", help="Create and validate the QFF without VPT2/VCI"
    )
    hybrid_vibrations = sub.add_parser(
        "hybrid-vibrations",
        help="Route large-amplitude path modes to DVR/VCI and ordinary modes to VPT2/GVPT2",
    )
    hybrid_vibrations.add_argument("--fchk", type=Path, required=True)
    hybrid_vibrations.add_argument(
        "--path-pair",
        type=Path,
        nargs=2,
        action="append",
        required=True,
        metavar=("LOWER", "UPPER"),
        help="Flanking geometries defining one aligned central path tangent; repeat for a block",
    )
    hybrid_vibrations.add_argument("--anharmonic-log", type=Path)
    hybrid_vibrations.add_argument("--dvr-levels", type=Path)
    hybrid_vibrations.add_argument(
        "--variational-transition",
        action="append",
        default=[],
        metavar="LOWER:UPPER[:LABEL]",
        help="Transition read from the DVR/VCI level table; defaults to 0:1",
    )
    hybrid_vibrations.add_argument("--gaussian-input", type=Path)
    hybrid_vibrations.add_argument("--checkpoint", help="Checkpoint used by the Gaussian input")
    hybrid_vibrations.add_argument(
        "--route",
        default="",
        help="Electronic model/state route without Freq, Geom or Guess keywords",
    )
    hybrid_vibrations.add_argument("--processors", type=int)
    hybrid_vibrations.add_argument("--memory")
    hybrid_vibrations.add_argument("--minimum-principal-overlap", type=float, default=0.90)
    hybrid_vibrations.add_argument("--minimum-projection-gap", type=float, default=0.10)
    hybrid_vibrations.add_argument("--maximum-active-projection", type=float, default=0.20)
    hybrid_vibrations.add_argument("--minimum-tangent-singular-value", type=float, default=1.0e-6)
    hybrid_vibrations.add_argument("--maximum-mode-orthogonality-error", type=float, default=1.0e-5)
    hybrid_vibrations.add_argument("--report", type=Path)
    hybrid_vibrations.add_argument("--csv", type=Path)
    dvr = sub.add_parser("dvr", help="Prepare scan/path DVR workflows")
    dvr_sub = dvr.add_subparsers(dest="dvr_command")
    dvr_prepare = dvr_sub.add_parser(
        "prepare", help="Prepare DVR manifest from a Gaussian scan log"
    )
    dvr_prepare.add_argument("log", type=Path)
    dvr_prepare.add_argument("--outdir", type=Path, required=True)
    dvr_prepare.add_argument("--figdir", type=Path)
    dvr_prepare.add_argument("--prefix", default="puckering_dvr")
    dvr_prepare.add_argument("--boundary", default="periodic")
    dvr_prepare.add_argument(
        "--solver",
        choices=("fourier", "sinc-dvr", "fortran-sinc-dvr", "fortran-gaussian"),
        default="fourier",
    )
    dvr_prepare.add_argument("--no-rotconst", action="store_true")
    dvr_prepare.add_argument("--no-cremer-pople", action="store_true")
    dvr_prepare.add_argument("--check-only", action="store_true")
    dvr_prepare.add_argument("--workers", type=int, default=1)
    dvr_prepare.add_argument("--xyzin", type=Path, help="Update this MATRIX xyzin with #DVR")
    dvr_run = dvr_sub.add_parser("run", help="Run DVR directly and update #DVR outputs")
    dvr_run.add_argument("log", type=Path, nargs="?")
    dvr_run.add_argument("--outdir", type=Path)
    dvr_run.add_argument("--figdir", type=Path)
    dvr_run.add_argument("--prefix", default="puckering_dvr")
    dvr_run.add_argument("--boundary", default="periodic")
    dvr_run.add_argument(
        "--solver",
        choices=("fourier", "sinc-dvr", "fortran-sinc-dvr", "fortran-gaussian"),
        default="fourier",
    )
    dvr_run.add_argument("--no-rotconst", action="store_true")
    dvr_run.add_argument("--no-cremer-pople", action="store_true")
    dvr_run.add_argument("--check-only", action="store_true")
    dvr_run.add_argument("--workers", type=int, default=1)
    dvr_run.add_argument(
        "--xyzin",
        type=Path,
        help="Read #DVR when LOG is omitted; otherwise update this MATRIX xyzin",
    )
    dvr_run.add_argument("--timeout", type=float)
    dvr_collect = dvr_sub.add_parser("collect", help="Collect post-run DVR outputs into #DVR")
    dvr_collect.add_argument("xyzin", type=Path)
    dvr_collect.add_argument(
        "--no-write",
        action="store_true",
        help="Read and summarize outputs without updating #DVR",
    )
