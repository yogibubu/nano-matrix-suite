"""TRINITY spectroscopy parser for the MATRIX command suite."""

from __future__ import annotations

from pathlib import Path


def add_commands(sub, *, root: Path) -> None:
    sati=sub.add_parser('sati',help='SATI electronic vibronic spectroscopy in native ESALC/GF coordinates')
    sati_sub=sati.add_subparsers(dest='sati_command')
    completion=sati_sub.add_parser('hdcpt2',help='Completed HDC-form Hamiltonians and vibronic FC/HT including hot bands')
    completion.add_argument('configuration',type=Path)
    completion.add_argument('--out',type=Path,required=True)
    anharmonic=sati_sub.add_parser('vpt2',help='Nonresonant SAM VPT2 wavefunctions and two-state Duschinsky FC/HT')
    anharmonic.add_argument('configuration',type=Path)
    anharmonic.add_argument('--out',type=Path,required=True)
    optical=sati_sub.add_parser('optical',help='ECD, CPL, weak-field MCD, degenerate TPA/TPCD with native FC/HT')
    optical.add_argument('configuration',type=Path)
    optical.add_argument('--out',type=Path,required=True)
    spectra=sati_sub.add_parser('vibronic',help='Harmonic FC/HT spectra with compiled TI and parallel TD')
    spectra.add_argument('configuration',type=Path)
    spectra.add_argument('--out',type=Path,required=True)
    raman=sati_sub.add_parser('raman',help='Coherent FC/HT resonance Raman, TI or analytic-intermediate TD')
    raman.add_argument('configuration',type=Path)
    raman.add_argument('--out',type=Path,required=True)
    trinity = sub.add_parser(
        "trinity",
        help="TRINITY vibrational and anharmonic spectroscopy",
    )
    trinity_sub = trinity.add_subparsers(dest="trinity_command")
    electronic=trinity_sub.add_parser('electronic-spectrum',help='Checkpointed full X/Y electronic response on retained orbitals; no new SCF')
    electronic.add_argument('configuration',type=Path)
    electronic.add_argument('--out',type=Path,required=True)
    spectral_plot=trinity_sub.add_parser('electronic-spectrum-plot',help='Export an independently qualified full electronic spectrum')
    spectral_plot.add_argument('spectrum',type=Path)
    spectral_plot.add_argument('--qualification',type=Path,required=True)
    spectral_plot.add_argument('--out',type=Path,required=True)
    spectral_plot.add_argument('--working',type=Path)
    spectral_plot.add_argument('--title')
    comparison=trinity_sub.add_parser('electronic-spectrum-compare',help='Compare retained response references and frozen optical models')
    comparison.add_argument('configuration',type=Path)
    comparison.add_argument('--out',type=Path,required=True)
    saddle = trinity_sub.add_parser('transition-state', help='Index-one saddle quantum normal form and local transmission')
    saddle.add_argument('configuration', type=Path)
    saddle.add_argument('--out', type=Path, required=True)

    completion=trinity_sub.add_parser('hdcpt2',help='Completed HDC-form vibrational energies and supplied operator intensities')
    completion.add_argument('configuration',type=Path)
    completion.add_argument('--out',type=Path,required=True)
    vibronic = trinity_sub.add_parser('vibronic', help='Two-state ESALC/GF harmonic FC/HT spectra, TI and analytic TD')
    vibronic.add_argument('configuration',type=Path)
    vibronic.add_argument('--out',type=Path,required=True)
    trinity_ir = trinity_sub.add_parser(
        "ir-from-fchk",
        help=(
            "Fit an ARCHITECT dipole surface from FCHK derivatives and calculate "
            "TRINITY harmonic IR intensities"
        ),
    )
    trinity_ir.add_argument("fchk", type=Path)
    trinity_ir.add_argument("--output", type=Path, required=True)
    trinity_ir.add_argument(
        "--surface-output",
        type=Path,
        help="also write the standalone fitted ARCHITECT property surface",
    )
    trinity_ir.add_argument("--displacement", type=float, default=0.02)
    trinity_ir.add_argument("--symmetry-tolerance", type=float, default=1.0e-10)


__all__ = ["add_commands"]
