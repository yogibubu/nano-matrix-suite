"""Backends argument parsers for the MATRIX command suite."""

from __future__ import annotations

from pathlib import Path

from ._calculation import add_calculation_authorization_arguments

def add_commands(sub, *, root: Path) -> None:
    gaussian = sub.add_parser("gaussian", help="Gaussian adapter and job utilities")
    gaussian_sub = gaussian.add_subparsers(dest="gaussian_command")
    gaussian_summary = gaussian_sub.add_parser("summary", help="Summarize a Gaussian log/out")
    gaussian_summary.add_argument("log", type=Path)
    gaussian_status = gaussian_sub.add_parser("status", help="Inspect Gaussian job state")
    gaussian_status.add_argument("workdir", type=Path)
    gaussian_run = gaussian_sub.add_parser("run", help="Run Gaussian from a work directory")
    gaussian_run.add_argument("workdir", type=Path)
    gaussian_run.add_argument("--executable")
    gaussian_run.add_argument("--input", type=Path)
    gaussian_run.add_argument("--background", action="store_true")
    gaussian_run.add_argument("--timeout", type=float)
    add_calculation_authorization_arguments(gaussian_run)
    gaussian_formchk = gaussian_sub.add_parser("formchk", help="Run formchk on a checkpoint file")
    gaussian_formchk.add_argument("chk", type=Path)
    gaussian_formchk.add_argument("fchk", type=Path, nargs="?")
    gaussian_formchk.add_argument("--executable", default=None)
    gaussian_formchk.add_argument("--timeout", type=float)
    gaussian_fchk = gaussian_sub.add_parser("fchk-summary", help="Summarize FCHK/QFF blocks")
    gaussian_fchk.add_argument("fchk", type=Path)
    gaussian_semidiagonal_input = gaussian_sub.add_parser(
        "semidiagonal-input",
        help="Write a Gaussian two-link vibrot/numerical-gradient input for F3ijj",
    )
    gaussian_semidiagonal_input.add_argument("output", type=Path)
    gaussian_semidiagonal_input.add_argument("--oldchk", required=True)
    gaussian_semidiagonal_input.add_argument("--route", default="#p B3LYP/6-31G(d)")
    gaussian_semidiagonal_input.add_argument("--harmonic-chk")
    gaussian_semidiagonal_input.add_argument("--cubic-chk")
    gaussian_semidiagonal_input.add_argument("--symmetry", default="sym=com")
    gaussian_semidiagonal_input.add_argument("--xyzin", type=Path)
    gaussian_semidiagonal_input.add_argument("--manifest", type=Path)
    gaussian_semidiagonal_input.add_argument("--no-manifest", action="store_true")
    gaussian_semidiagonal_summary = gaussian_sub.add_parser(
        "semidiagonal-summary",
        help="Summarize Gaussian semidiagonal cubic rovibrational output",
    )
    gaussian_semidiagonal_summary.add_argument("log", type=Path)
    gaussian_semidiagonal_summary.add_argument("--json", action="store_true")
    gaussian_semidiagonal_promote = gaussian_sub.add_parser(
        "semidiagonal-promote",
        help="Summarize and promote Gaussian semidiagonal rovibrational output into xyzin",
    )
    gaussian_semidiagonal_promote.add_argument("log", type=Path)
    gaussian_semidiagonal_promote.add_argument("xyzin", type=Path)
    gaussian_semidiagonal_promote.add_argument("--json", action="store_true")
    gaussian_promote_fchk = gaussian_sub.add_parser(
        "promote-fchk",
        help="Promote Gaussian FCHK Hessian/normal-mode/QFF data into a MATRIX xyzin",
    )
    gaussian_promote_fchk.add_argument("fchk", type=Path)
    gaussian_promote_fchk.add_argument("xyzin", type=Path)
    gaussian_promote_fchk.add_argument("--no-cartesian-hessian", action="store_true")
    gaussian_promote_fchk.add_argument("--no-normal-modes", action="store_true")
    gaussian_promote_fchk.add_argument("--no-qff", action="store_true")
    gaussian_promote_fchk.add_argument("--no-electronic", action="store_true")
    gaussian_promote_fchk.add_argument("--no-orbitals", action="store_true")
    gaussian_promote_log_hessian = gaussian_sub.add_parser(
        "promote-log-hessian",
        help="Promote a printed Gaussian log Cartesian Hessian into a MATRIX xyzin",
    )
    gaussian_promote_log_hessian.add_argument("log", type=Path)
    gaussian_promote_log_hessian.add_argument("xyzin", type=Path)
    gaussian_promote_log_hessian.add_argument("--no-normal-modes", action="store_true")
    gaussian_promote_electronic = gaussian_sub.add_parser(
        "promote-electronic",
        help="Promote Gaussian electronic states/transitions into a MATRIX xyzin",
    )
    gaussian_promote_electronic.add_argument("log", type=Path)
    gaussian_promote_electronic.add_argument("xyzin", type=Path)
    gaussian_promote_electronic.add_argument("--no-electronic", action="store_true")
    gaussian_promote_electronic.add_argument("--no-transitions", action="store_true")
    gaussian_promote_electronic.add_argument(
        "--orbital-file",
        type=Path,
        action="append",
        default=[],
        help="Register an external Molden/Cube/FCHK orbital or density file in #ORBITALS",
    )
    gaussian_promote_rovib = gaussian_sub.add_parser(
        "promote-rovib",
        help="Promote Gaussian rovibrational log data into a MATRIX xyzin",
    )
    gaussian_promote_rovib.add_argument("log", type=Path)
    gaussian_promote_rovib.add_argument("xyzin", type=Path)
    gaussian_promote_rovib.add_argument("--no-vibrational", action="store_true")
    gaussian_promote_rovib.add_argument("--no-rotational", action="store_true")
    gaussian_promote_rovib.add_argument("--no-deltabvib", action="store_true")
    gaussian_promote_rovib.add_argument("--no-semidiagonal-cubic", action="store_true")
    gaussian_promote_rovib.add_argument("--no-invert-imaginary", action="store_true")
    gaussian_promote_rovib.add_argument(
        "--exclude-mode",
        type=int,
        action="append",
        default=[],
        help="Exclude a normal-mode index from alpha-derived DeltaBvib",
    )
    gaussian_promote_quadrupole = gaussian_sub.add_parser(
        "promote-quadrupole",
        help="Promote Gaussian nuclear quadrupole coupling constants into #PROPERTIES",
    )
    gaussian_promote_quadrupole.add_argument("log", type=Path)
    gaussian_promote_quadrupole.add_argument("xyzin", type=Path)
    molpro = sub.add_parser("molpro", help="Molpro output adapter utilities")
    molpro_sub = molpro.add_subparsers(dest="molpro_command")
    molpro_status = molpro_sub.add_parser("status", help="Inspect Molpro job state")
    molpro_status.add_argument("workdir", type=Path)
    molpro_status.add_argument("--input", type=Path)
    molpro_status.add_argument("--output", type=Path)
    molpro_run = molpro_sub.add_parser("run", help="Run Molpro from a work directory")
    molpro_run.add_argument("workdir", type=Path)
    molpro_run.add_argument("--executable")
    molpro_run.add_argument("--input", type=Path)
    molpro_run.add_argument("--output", type=Path)
    molpro_run.add_argument("--background", action="store_true")
    molpro_run.add_argument("--timeout", type=float)
    molpro_run.add_argument("--extra-arg", action="append", default=[])
    add_calculation_authorization_arguments(molpro_run)
    molpro_summary = molpro_sub.add_parser("summary", help="Summarize a Molpro output")
    molpro_summary.add_argument("output", type=Path)
    molpro_promote = molpro_sub.add_parser(
        "promote",
        help="Preprocess a Molpro output into a MATRIX xyzin",
    )
    molpro_promote.add_argument("output", type=Path)
    molpro_promote.add_argument("xyzin", type=Path)
    molpro_promote.add_argument("--symmetry-distance", type=float, default=1.0e-3)
    molpro_promote.add_argument("--symmetry-inertia", type=float, default=1.0e-3)
    molpro_promote.add_argument("--max-rotation-order", type=int, default=6)
    molpro_promote_quadrupole = molpro_sub.add_parser(
        "promote-quadrupole",
        help="Convert Molpro EFG tensors into quadrupole #PROPERTIES records",
    )
    molpro_promote_quadrupole.add_argument("output", type=Path)
    molpro_promote_quadrupole.add_argument("xyzin", type=Path)
    molpro_promote_quadrupole.add_argument("--atom", type=int, help="One-based EFG nucleus")
    molpro_promote_quadrupole.add_argument(
        "--isotope",
        help="Isotope label such as 14N; default uses MATRIX isotope table for the atom",
    )
    molpro_molden = molpro_sub.add_parser(
        "molden",
        help="Register a Molpro-produced Molden orbital file in #ORBITALS",
    )
    molpro_molden.add_argument("output", type=Path)
    molpro_molden.add_argument("xyzin", type=Path)
    molpro_molden.add_argument("--molden", type=Path, help="Molden file produced by Molpro")
    orca = sub.add_parser("orca", help="ORCA job utilities")
    orca_sub = orca.add_subparsers(dest="orca_command")
    orca_status = orca_sub.add_parser("status", help="Inspect ORCA job state")
    orca_status.add_argument("workdir", type=Path)
    orca_status.add_argument("--input", type=Path)
    orca_status.add_argument("--output", type=Path)
    orca_run = orca_sub.add_parser("run", help="Run ORCA from a work directory")
    orca_run.add_argument("workdir", type=Path)
    orca_run.add_argument("--executable")
    orca_run.add_argument("--input", type=Path)
    orca_run.add_argument("--output", type=Path)
    orca_run.add_argument("--background", action="store_true")
    orca_run.add_argument("--timeout", type=float)
    orca_run.add_argument("--extra-arg", action="append", default=[])
    add_calculation_authorization_arguments(orca_run)
    orca_summary = orca_sub.add_parser("summary", help="Summarize an ORCA output")
    orca_summary.add_argument("output", type=Path)
    orca_promote = orca_sub.add_parser(
        "promote",
        help="Preprocess an ORCA output and optional Hessian into a MATRIX xyzin",
    )
    orca_promote.add_argument("output", type=Path)
    orca_promote.add_argument("xyzin", type=Path)
    orca_promote.add_argument("--symmetry-distance", type=float, default=1.0e-3)
    orca_promote.add_argument("--symmetry-inertia", type=float, default=1.0e-3)
    orca_promote.add_argument("--max-rotation-order", type=int, default=6)
    orca_promote_quadrupole = orca_sub.add_parser(
        "promote-quadrupole",
        help="Promote ORCA quadrupole/EFG data into #PROPERTIES",
    )
    orca_promote_quadrupole.add_argument("output", type=Path)
    orca_promote_quadrupole.add_argument("xyzin", type=Path)
    orca_molden = orca_sub.add_parser(
        "molden",
        help="Convert ORCA GBW to Molden with orca_2mkl and register #ORBITALS",
    )
    orca_molden.add_argument("gbw", type=Path)
    orca_molden.add_argument("xyzin", type=Path)
    orca_molden.add_argument("--output", type=Path, help="Destination Molden file")
    orca_molden.add_argument("--executable", default="orca_2mkl")
    orca_molden.add_argument("--timeout", type=float)
    nwchem = sub.add_parser("nwchem", help="NWChem job utilities")
    nwchem_sub = nwchem.add_subparsers(dest="nwchem_command")
    nwchem_status = nwchem_sub.add_parser("status", help="Inspect NWChem job state")
    nwchem_status.add_argument("workdir", type=Path)
    nwchem_status.add_argument("--input", type=Path)
    nwchem_status.add_argument("--output", type=Path)
    nwchem_run = nwchem_sub.add_parser("run", help="Run NWChem from a work directory")
    nwchem_run.add_argument("workdir", type=Path)
    nwchem_run.add_argument("--executable")
    nwchem_run.add_argument("--input", type=Path)
    nwchem_run.add_argument("--output", type=Path)
    nwchem_run.add_argument("--background", action="store_true")
    nwchem_run.add_argument("--timeout", type=float)
    nwchem_run.add_argument("--extra-arg", action="append", default=[])
    add_calculation_authorization_arguments(nwchem_run)
    mrcc = sub.add_parser("mrcc", help="MRCC output adapter utilities")
    mrcc_sub = mrcc.add_subparsers(dest="mrcc_command")
    mrcc_status = mrcc_sub.add_parser("status", help="Inspect MRCC job state")
    mrcc_status.add_argument("workdir", type=Path)
    mrcc_status.add_argument("--input", type=Path)
    mrcc_status.add_argument("--output", type=Path)
    mrcc_run = mrcc_sub.add_parser("run", help="Run MRCC from a work directory")
    mrcc_run.add_argument("workdir", type=Path)
    mrcc_run.add_argument("--executable")
    mrcc_run.add_argument("--input", type=Path)
    mrcc_run.add_argument("--output", type=Path)
    mrcc_run.add_argument("--background", action="store_true")
    mrcc_run.add_argument("--timeout", type=float)
    mrcc_run.add_argument("--extra-arg", action="append", default=[])
    add_calculation_authorization_arguments(mrcc_run)
    mrcc_summary = mrcc_sub.add_parser("summary", help="Summarize an MRCC output")
    mrcc_summary.add_argument("output", type=Path)
    mrcc_promote = mrcc_sub.add_parser(
        "promote",
        help="Preprocess an MRCC output into a MATRIX xyzin",
    )
    mrcc_promote.add_argument("output", type=Path)
    mrcc_promote.add_argument("xyzin", type=Path)
    mrcc_promote.add_argument("--symmetry-distance", type=float, default=1.0e-3)
    mrcc_promote.add_argument("--symmetry-inertia", type=float, default=1.0e-3)
    mrcc_promote.add_argument("--max-rotation-order", type=int, default=6)
    cfour = sub.add_parser("cfour", help="CFOUR job utilities")
    cfour_sub = cfour.add_subparsers(dest="cfour_command")
    cfour_status = cfour_sub.add_parser("status", help="Inspect CFOUR job state")
    cfour_status.add_argument("workdir", type=Path)
    cfour_status.add_argument("--input", type=Path)
    cfour_status.add_argument("--output", type=Path)
    cfour_run = cfour_sub.add_parser("run", help="Run CFOUR from a work directory")
    cfour_run.add_argument("workdir", type=Path)
    cfour_run.add_argument("--executable")
    cfour_run.add_argument("--input", type=Path)
    cfour_run.add_argument("--output", type=Path)
    cfour_run.add_argument("--background", action="store_true")
    cfour_run.add_argument("--timeout", type=float)
    cfour_run.add_argument("--extra-arg", action="append", default=[])
    add_calculation_authorization_arguments(cfour_run)
    xtb = sub.add_parser("xtb", help="xTB job and output adapter utilities")
    xtb_sub = xtb.add_subparsers(dest="xtb_command")
    xtb_status = xtb_sub.add_parser("status", help="Inspect xTB job state")
    xtb_status.add_argument("workdir", type=Path)
    xtb_status.add_argument("--input", type=Path)
    xtb_status.add_argument("--output", type=Path)
    xtb_run = xtb_sub.add_parser("run", help="Run xTB from a work directory")
    xtb_run.add_argument("workdir", type=Path)
    xtb_run.add_argument("--executable")
    xtb_run.add_argument("--input", type=Path)
    xtb_run.add_argument("--output", type=Path)
    xtb_run.add_argument("--background", action="store_true")
    xtb_run.add_argument("--timeout", type=float)
    xtb_run.add_argument("--extra-arg", action="append", default=[])
    add_calculation_authorization_arguments(xtb_run)
    xtb_summary = xtb_sub.add_parser("summary", help="Summarize an xTB output")
    xtb_summary.add_argument("output", type=Path)
    xtb_summary.add_argument("--geometry", type=Path)
    pyscf = sub.add_parser("pyscf", help="PySCF job and structured-output utilities")
    pyscf_sub = pyscf.add_subparsers(dest="pyscf_command")
    pyscf_status = pyscf_sub.add_parser("status", help="Inspect PySCF job state")
    pyscf_status.add_argument("workdir", type=Path)
    pyscf_status.add_argument("--input", type=Path)
    pyscf_status.add_argument("--output", type=Path)
    pyscf_run = pyscf_sub.add_parser("run", help="Run a PySCF script from a work directory")
    pyscf_run.add_argument("workdir", type=Path)
    pyscf_run.add_argument("--executable")
    pyscf_run.add_argument("--input", type=Path)
    pyscf_run.add_argument("--output", type=Path)
    pyscf_run.add_argument("--background", action="store_true")
    pyscf_run.add_argument("--timeout", type=float)
    pyscf_run.add_argument("--extra-arg", action="append", default=[])
    add_calculation_authorization_arguments(pyscf_run)
    pyscf_summary = pyscf_sub.add_parser("summary", help="Summarize a MATRIX PySCF output")
    pyscf_summary.add_argument("output", type=Path)
    et = sub.add_parser("et", help="eT job utilities")
    et_sub = et.add_subparsers(dest="et_command")
    et_status = et_sub.add_parser("status", help="Inspect eT job state")
    et_status.add_argument("workdir", type=Path)
    et_status.add_argument("--input", type=Path)
    et_status.add_argument("--output", type=Path)
    et_run = et_sub.add_parser("run", help="Run eT from a work directory")
    et_run.add_argument("workdir", type=Path)
    et_run.add_argument("--executable")
    et_run.add_argument("--input", type=Path)
    et_run.add_argument("--output", type=Path)
    et_run.add_argument("--background", action="store_true")
    et_run.add_argument("--timeout", type=float)
    et_run.add_argument("--extra-arg", action="append", default=[])
    add_calculation_authorization_arguments(et_run)
